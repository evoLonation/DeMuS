from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Union, overload
from PIL import Image
import cv2
import h5py
import numpy as np
from jaxtyping import Float, Bool, UInt8, Shaped, jaxtyped
from torch import Tensor, tensor
from torchvision.transforms import Compose, CenterCrop, Normalize, InterpolationMode
import torch
from torchvision.transforms import functional as F

from common.image import normalize_image, resize_image, resize_mask
from common.image_size import ImageResize, ImageSize
from common.utils import string_to_seed
from data.matrix import combine_affine, get_translation_matrix


type ImageTransform = Callable[
    [Float[Tensor, "... C H W"]], Float[Tensor, "... C H2 W2"]
]
type MaskTransform = Callable[[Bool[Tensor, "... H W"]], Bool[Tensor, "... H2 W2"]]


@dataclass
class RandomAffineConfig:
    scale: list[float] | None
    max_translate: int
    seed: int
    min_degree: float = -180.0
    max_degree: float = 180.0
    category: str = "default"


@dataclass
class Transform:
    resize: ImageResize | None = None
    image_transform: ImageTransform = lambda x: x
    mask_transform: MaskTransform = lambda x: x
    affine: RandomAffineConfig | None = None
    _created_by_factory: bool = False

    @dataclass
    class _AffineParamsCache:
        size: int
        angles: Tensor
        translates: Tensor
        generator: torch.Generator
        # 用于修复 affine 采样受顺序的影响，但是和之前的实验结果会对不上，因此选择性关闭，之后跑新实验再开启
        translate_generator: torch.Generator
        angle_generator: torch.Generator
        sample_order_bugfix: bool = False

    _affine_params_cache: dict[str, _AffineParamsCache] = field(
        default_factory=dict, init=False, repr=False
    )

    @staticmethod
    def create(
        resize: ImageResize | None = None,
        affine: RandomAffineConfig | None = None,
        center_crop: ImageSize | None = None,
        other_transform: Any = None,
        image_normalize: Any = None,
    ) -> "Transform":
        """
        image: resize(load_size) -> to_float -> random_affine -> center_crop -> other_transform -> normalize
        mask: resize(load_size) -> to_bool -> random_affine -> center_crop -> other_transform
        """
        image_transform = [
            CenterCrop(center_crop.hw()) if center_crop is not None else lambda x: x,
            other_transform if other_transform is not None else lambda x: x,
            image_normalize if image_normalize is not None else lambda x: x,
        ]
        mask_transform = [
            CenterCrop(center_crop.hw()) if center_crop is not None else lambda x: x,
            other_transform if other_transform is not None else lambda x: x,
        ]
        return Transform(
            resize=resize,
            image_transform=Compose(image_transform),
            mask_transform=Compose(mask_transform),
            affine=affine,
            _created_by_factory=True,
        )

    @property
    def is_created_by_factory(self) -> bool:
        return self._created_by_factory

    @property
    def center_crop(self) -> ImageSize | None:
        assert (
            self._created_by_factory
        ), "center_crop is only available for Transform created by Transform.create()"
        assert isinstance(self.image_transform, Compose)
        compose = self.image_transform.transforms
        center_crop = compose[0]
        if isinstance(center_crop, CenterCrop):
            return ImageSize.fromhw(center_crop.size)  # type: ignore
        else:
            return None

    @property
    def other_transform(self) -> Any:
        assert (
            self._created_by_factory
        ), "other_transform is only available for Transform created by Transform.create()"
        assert isinstance(self.image_transform, Compose)
        compose = self.image_transform.transforms
        other_transform = compose[1]
        return other_transform

    @jaxtyped(typechecker=None)
    def resize_and_normalize_image(
        self, image: UInt8[Tensor, "C H W"]
    ) -> Float[Tensor, "C H2 W2"]:
        if self.resize is not None:
            image = resize_image(image, self.resize)
        image = normalize_image(image)
        return image

    @jaxtyped(typechecker=None)
    def resize_mask(self, mask: Bool[Tensor, "H W"]) -> Bool[Tensor, "H2 W2"]:
        if self.resize is not None:
            mask = resize_mask(mask, self.resize)
        return mask

    @jaxtyped(typechecker=None)
    def apply_image_after_resize(
        self, image: Float[Tensor, "C H W"], index: int
    ) -> Float[Tensor, "C H2 W2"]:
        if self.affine is not None:
            affine = self.get_affine_params_for_index(index)
            image = affine.apply_image(image)
        return self.image_transform(image)

    @jaxtyped(typechecker=None)
    def apply_mask_after_resize(
        self, mask: Bool[Tensor, "H W"], index: int
    ) -> Bool[Tensor, "H2 W2"]:
        if self.affine is not None:
            affine = self.get_affine_params_for_index(index)
            mask = affine.apply_mask(mask)
        return self.mask_transform(mask)

    def _get_affine_cache(self) -> _AffineParamsCache:
        assert self.affine is not None, "Transform.affine is not set."
        cached = self._affine_params_cache.get(self.affine.category)
        if cached is None:
            seed = self.affine.seed + string_to_seed(self.affine.category)
            generator = torch.Generator().manual_seed(seed)
            cached = self._AffineParamsCache(
                size=0,
                angles=torch.empty(0, dtype=torch.float32),
                translates=torch.empty((0, 2), dtype=torch.int64),
                generator=generator,
                # 使用独立随机流，保证角度采样不受 translate 采样批量大小影响
                translate_generator=torch.Generator().manual_seed(seed),
                angle_generator=torch.Generator().manual_seed(seed),
            )
            self._affine_params_cache[self.affine.category] = cached
        return cached

    def _ensure_affine_capacity(self, cache: _AffineParamsCache, min_size: int) -> None:
        if cache.size >= min_size:
            return
        new_size = max(min_size, max(1, cache.size * 2))
        add_count = new_size - cache.size
        assert self.affine is not None
        translates = torch.randint(
            low=-self.affine.max_translate,
            high=self.affine.max_translate + 1,
            size=(add_count, 2),
            generator=(
                cache.generator
                if not cache.sample_order_bugfix
                else cache.translate_generator
            ),
        )
        min_degree = self.affine.min_degree
        max_degree = self.affine.max_degree
        if min_degree == max_degree:
            angles = torch.full((add_count,), min_degree)
        else:
            angles = (
                torch.rand(
                    add_count,
                    generator=(
                        cache.generator
                        if not cache.sample_order_bugfix
                        else cache.angle_generator
                    ),
                )
                * (max_degree - min_degree)
                + min_degree
            )
        cache.angles = angles if cache.size == 0 else torch.cat([cache.angles, angles])
        cache.translates = (
            translates if cache.size == 0 else torch.cat([cache.translates, translates])
        )
        cache.size = new_size

    def get_affine_params_for_index(self, index: int) -> "AffineTransform":
        assert self.affine is not None, "Transform.affine is not set."
        cache = self._get_affine_cache()
        self._ensure_affine_capacity(cache, index + 1)
        angle = float(cache.angles[index].item())
        translate_tensor = cache.translates[index]
        translate = (
            int(translate_tensor[0].item()),
            int(translate_tensor[1].item()),
        )
        scale = 1.0 if self.affine.scale is None else self.affine.scale[index]
        return AffineTransform(scale=scale, rotate_degree=angle, translate=translate)

    def get_origin(self) -> "Transform":
        """
        Get a Transform that only contains resize, affine and center_crop, without other transforms.
        """
        return Transform.create(
            resize=self.resize, affine=self.affine, center_crop=self.center_crop
        )


@dataclass
class AffineTransform:
    scale: float
    rotate_degree: float
    translate: tuple[int, int]

    def apply_tensor(
        self, image: Tensor, *, interpolation: InterpolationMode, fill: float = 0.0
    ) -> Tensor:
        image_2d = False
        if image.ndim == 2:
            image = image.unsqueeze(0)
            image_2d = True
        out = F.affine(
            image,
            angle=self.rotate_degree,
            translate=self.translate,  # type: ignore
            scale=self.scale,
            shear=[0.0, 0.0],
            interpolation=interpolation,
            fill=fill,  # type: ignore
        )
        if image_2d:
            out = out.squeeze(0)
        return out

    def apply_image(self, image: Tensor, *, fill: float = 0.0) -> Tensor:
        return self.apply_tensor(
            image, interpolation=InterpolationMode.BILINEAR, fill=fill
        )

    def apply_mask(self, mask: Tensor) -> Tensor:
        return (
            self.apply_tensor(
                mask.float(), interpolation=InterpolationMode.NEAREST, fill=0.0
            )
            > 0.5
        )

    def apply_align_mat(
        self, align_mat: Float[Tensor, "2 3"], hw: tuple[int, int]
    ) -> Float[Tensor, "2 3"]:
        H, W = hw
        cx, cy = W / 2.0, H / 2.0
        rotate = cv2.getRotationMatrix2D(
            center=(cx, cy), angle=-self.rotate_degree, scale=self.scale
        )
        translation = get_translation_matrix(self.translate[0], self.translate[1])
        mat = torch.tensor(
            combine_affine(translation, rotate),
            dtype=align_mat.dtype,
            device=align_mat.device,
        )
        mat3 = torch.eye(3, dtype=mat.dtype, device=mat.device)
        mat3[:2] = mat
        inv_mat3 = torch.linalg.inv(mat3)
        sample_mat3 = torch.eye(3, dtype=mat.dtype, device=mat.device)
        sample_mat3[:2] = align_mat
        sample_mat3 = sample_mat3 @ inv_mat3
        return sample_mat3[:2]
