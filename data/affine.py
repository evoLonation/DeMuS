from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence, override
import math

import torch
from common.utils import string_to_seed
from data.align import AlignedSample
from data.background import BgMaskSample
from data.base import Dataset, DatasetOverrideGetItem
from data.detection_dataset import (
    DetectionDataset,
    MixinSampleHelper,
    TensorSample,
    TensorSampleBatch,
)
from jaxtyping import Float, Int
from torch import Tensor

from data.utils import Transform
from torchvision.transforms.functional import affine as tv_affine, InterpolationMode


@dataclass
class AffineSample_(MixinSampleHelper):
    rotate_degree: float
    translate: tuple[int, int]

    @override
    @classmethod
    def mixin_collate_fn(
        cls, mixin_batch: Sequence["AffineSample_"], origin_batch
    ) -> "AffineBatch_":
        rotate_degrees = torch.tensor([sample.rotate_degree for sample in mixin_batch])
        translates = torch.tensor([sample.translate for sample in mixin_batch])
        return AffineBatch_(rotate_degrees=rotate_degrees, translates=translates)


@dataclass
class AffineBatch_:
    rotate_degrees: Float[Tensor, "B"]
    translates: Int[Tensor, "B 2"]


if TYPE_CHECKING:

    class AffineSample(TensorSample, AffineSample_): ...

    class AffineSampleBatch(TensorSampleBatch, AffineBatch_): ...

else:
    AffineSample = AffineSample_
    AffineSampleBatch = AffineBatch_


class RandAffineDataset(DetectionDataset):
    def __init__(
        self,
        base_dataset: DetectionDataset,
        max_translate: int,
        seed: int = 42,
        circle_categories: list[str] | None = None,
        rect_categories: list[str] | None = None,
        rect_max_degree: float = 90.0,
    ):
        self.base_dataset = base_dataset
        self.max_translate = max_translate
        self.seed = seed
        self.circle_categories = set(circle_categories or [])
        self.rect_categories = set(rect_categories or [])
        self.rect_max_degree = rect_max_degree
        self._category_params: dict[str, tuple[Tensor, Int[Tensor, "N 2"]]] = {}
        super().__init__(
            name=f"{base_dataset.get_name()}(affine)",
            categories=base_dataset.get_categories(),
        )

    def transform(
        self,
        sample: TensorSample,
        rotate_degree: float,
        translate: tuple[int, int],
        transform: Transform,
    ) -> TensorSample:
        def apply_affine(
            image: Tensor,
            interpolation: InterpolationMode,
            *,
            fill: float = 0.0,
        ) -> Tensor:
            image_2d = False
            if image.ndim == 2:
                image = image.unsqueeze(0)
                image_2d = True
            out = tv_affine(
                image,
                angle=rotate_degree,
                translate=translate, # type: ignore
                scale=1.0,
                shear=[0.0, 0.0],
                interpolation=interpolation,
                fill=fill, # type: ignore
            )
            if image_2d:
                out = out.squeeze(0)
            return out

        image = sample.image
        mask = sample.mask
        image = apply_affine(image, InterpolationMode.BILINEAR, fill=0.0)
        mask = apply_affine(mask.float(), InterpolationMode.NEAREST, fill=0.0) > 0.5

        if sample.is_mixin(BgMaskSample):
            mixin = sample.to(BgMaskSample)
            bg_mask = mixin.bg_mask
            bg_mask = (
                apply_affine(bg_mask.float(), InterpolationMode.NEAREST, fill=0.0) > 0.5
            )
            mixin.bg_mask = bg_mask

        if sample.is_mixin(AlignedSample):
            mixin = sample.to(AlignedSample)
            H, W = image.shape[-2:]
            cx, cy = W / 2.0, H / 2.0
            rad = math.radians(rotate_degree)
            cos_v = math.cos(rad)
            sin_v = math.sin(rad)
            tx = (1 - cos_v) * cx - sin_v * cy + translate[0]
            ty = sin_v * cx + (1 - cos_v) * cy + translate[1]
            mat = torch.tensor(
                [[cos_v, -sin_v, tx], [sin_v, cos_v, ty]],
                dtype=mixin.align_mat.dtype,
                device=mixin.align_mat.device,
            )
            mat3 = torch.eye(3, dtype=mat.dtype, device=mat.device)
            mat3[:2] = mat
            inv_mat3 = torch.linalg.inv(mat3)
            sample_mat3 = torch.eye(3, dtype=mat.dtype, device=mat.device)
            sample_mat3[:2] = mixin.align_mat
            sample_mat3 = sample_mat3 @ inv_mat3
            mixin.align_mat = sample_mat3[:2]

        # 处理CenterCrop对 align_mat 的影响
        if sample.is_mixin(AlignedSample) and transform.center_crop is not None:
            mixin = sample.to(AlignedSample)
            crop_h, crop_w = transform.center_crop.hw()
            H, W = image.shape[-2:]
            top = max(0, (H - crop_h) // 2)
            left = max(0, (W - crop_w) // 2)
            if top != 0 or left != 0:
                crop_mat3 = torch.eye(
                    3, dtype=mixin.align_mat.dtype, device=mixin.align_mat.device
                )
                crop_mat3[0, 2] = float(left)
                crop_mat3[1, 2] = float(top)
                sample_mat3 = torch.eye(
                    3, dtype=mixin.align_mat.dtype, device=mixin.align_mat.device
                )
                sample_mat3[:2] = mixin.align_mat
                sample_mat3 = sample_mat3 @ crop_mat3
                mixin.align_mat = sample_mat3[:2]

        image = transform.image_transform(image)
        mask = transform.mask_transform(mask)
        sample.image = image
        sample.mask = mask
        if sample.is_mixin(BgMaskSample):
            mixin = sample.to(BgMaskSample)
            mixin.bg_mask = transform.mask_transform(mixin.bg_mask)
        return sample

    # 通过旋转和平移变换 sample 并返回变换后的 sample
    # 包括 image、mask，如果是BgMaskSample，还要变换 bg_mask; 如果是 AlignedSample，还要变换 align_mat

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        # 先通过 generator 随机生成变换参数，然后调用 transform 得到变换后的 sample, 最后mixin AffineSample_ 得到返回值
        tensor_dataset = self.base_dataset.get_tensor(
            category, Transform.create(transform.resize)
        )
        if category not in self._category_params:
            data_size = self.base_dataset.get_data_size(category)
            seed = self.seed + string_to_seed(category)
            generator = torch.Generator().manual_seed(seed)
            translates = torch.randint(
                low=-self.max_translate,
                high=self.max_translate + 1,
                size=(data_size, 2),
                generator=generator,
            )
            if category in self.circle_categories:
                angles = torch.zeros(data_size)
            elif category in self.rect_categories:
                angles = (
                    torch.rand(data_size, generator=generator)
                    * (2 * self.rect_max_degree)
                    - self.rect_max_degree
                )
            else:
                angles = torch.rand(data_size, generator=generator) * 360 - 180
            self._category_params[category] = (angles, translates)
        angles, translates = self._category_params[category]

        origin_getitem = tensor_dataset.__getitem__

        def getitem_override(index: int) -> TensorSample:
            sample = origin_getitem(index)
            angle = float(angles[index].item())
            translate_tensor = translates[index]
            translate = (
                int(translate_tensor[0].item()),
                int(translate_tensor[1].item()),
            )
            sample = self.transform(sample, angle, translate, transform)
            return sample.mixin(AffineSample_(rotate_degree=angle, translate=translate))

        return DatasetOverrideGetItem(tensor_dataset, getitem_override)

    def get_data_size(self, category: str) -> int:
        return self.base_dataset.get_data_size(category)

    def get_labels(self, category: str) -> Dataset[bool]:
        return self.base_dataset.get_labels(category)

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        return self.base_dataset.get_anomaly_types(category)
