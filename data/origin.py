from jaxtyping import UInt8, jaxtyped
import torch
from torch import Tensor
from typing import Any, Protocol, Sequence, cast, override, runtime_checkable
from dataclasses import dataclass
from torchvision.transforms import Compose, CenterCrop

from common.image import denormalize_image
from data.base import Dataset, DatasetOverrideGetItem
from data.detection_dataset import (
    DetectionDataset,
    MixinSampleHelper,
    TensorSample,
    TensorSampleBatch,
)
from data.utils import Transform


@dataclass
class OriginSample(MixinSampleHelper["OriginSample"]):
    origin_image: UInt8[Tensor, "3 H W"]

    @override
    @jaxtyped(typechecker=None)
    @classmethod
    def mixin_collate_fn(
        cls, mixin_batch: Sequence["OriginSample"], origin_batch
    ) -> "OriginSampleBatch":
        return OriginSampleBatch(
            torch.stack([sample.origin_image for sample in mixin_batch], dim=0)
        )


@dataclass
class OriginSampleBatch:
    origin_images: UInt8[Tensor, "B 3 H W"]


class OriginDataset(DetectionDataset):
    def __init__(self, base_dataset: DetectionDataset):
        self._base_dataset = base_dataset

    def __getattribute__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            return self._base_dataset.__getattribute__(name)

    @override
    def get_tensor(  # type: ignore
        self, category: str, transform: Transform
    ) -> Dataset[TensorSample]:
        base_tensor_dataset = self._base_dataset.get_tensor(category, transform)
        resize = transform.resize
        center_crop = transform.center_crop

        tensor_data = self._base_dataset.get_tensor(category, transform)
        origin_data = self._base_dataset.get_tensor(
            category,
            Transform.create(
                resize=resize,
                center_crop=center_crop,
                image_normalize=None,
                affine=transform.affine,
            ),
        )

        def get_item(idx: int) -> TensorSample:
            return tensor_data[idx].mixin(
                OriginSample(denormalize_image(origin_data[idx].image))
            )

        return DatasetOverrideGetItem(base_tensor_dataset, get_item)
