from __future__ import annotations
from beartype import beartype
import cv2
from jaxtyping import Float, UInt8, Bool, jaxtyped, Shaped

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, overload

import numpy as np
import torch
from PIL import Image as PIL
from torch import Tensor, tensor
from torchvision.transforms import functional as F

from common.image_size import ImageResize, ImageSize


ImageTensorType = (
    Float[Tensor, "*C H W"] | UInt8[Tensor, "*C H W"] | Bool[Tensor, "H W"]
)
ImageBatchTensorType = (
    Float[Tensor, "N *C H W"] | UInt8[Tensor, "N *C H W"] | Bool[Tensor, "N H W"]
)


@jaxtyped(typechecker=beartype)
@dataclass(slots=True)
class Image:
    """
    Lightweight image wrapper.
    """

    _tensor: ImageTensorType

    def __post_init__(self) -> None:
        if self.is_float:
            assert (
                self._tensor.min() >= -0.001 and self._tensor.max() <= 1.001
            ), f"Float image tensor must be in range [0.0, 1.0]: {self._tensor.min().item()} to {self._tensor.max().item()}"
            self._tensor = torch.clamp(self._tensor, 0.0, 1.0)

    # ---- Constructors -------------------------------------------------
    @classmethod
    def from_path(
        cls, path: Path, *, resize: ImageResize | None = None, is_mask: bool = False
    ) -> "Image":
        if is_mask:
            return cls(generate_mask(path, resize=resize))
        else:
            return cls(generate_image(path, resize=resize))

    @classmethod
    def from_pil(
        cls,
        img: PIL.Image,
        *,
        resize: ImageResize | None = None,
        is_mask: bool = False,
    ) -> "Image":
        if is_mask:
            return cls(to_mask(img, resize=resize))
        else:
            ret = cls(to_tensor_image(img))
            if resize is not None:
                ret.resize(resize)
            return ret

    @jaxtyped(typechecker=None)
    @classmethod
    def from_numpy(cls, array: UInt8[np.ndarray, "H W *C"]) -> "Image":
        return cls(to_tensor_image(array))

    @jaxtyped(typechecker=None)
    @classmethod
    def from_cv2(cls, array: UInt8[np.ndarray, "H W *C"]) -> "Image":
        return cls(from_cv2_image(array))

    @jaxtyped(typechecker=None)
    @classmethod
    def from_tensor(
        cls,
        tensor: ImageTensorType,
    ) -> "Image":
        return cls(tensor)

    @overload
    @classmethod
    def create(
        cls, path: Path, *, resize: ImageResize | None = None, is_mask: bool = False
    ) -> "Image": ...
    @overload
    @classmethod
    def create(
        cls, img: PIL.Image, *, resize: ImageResize | None = None, is_mask: bool = False
    ) -> "Image": ...
    @overload
    @classmethod
    def create(
        cls, array: UInt8[np.ndarray, "H W *C"], *, is_cv2: bool = False
    ) -> "Image": ...
    @overload
    @classmethod
    def create(cls, tensor: ImageTensorType) -> "Image": ...

    @classmethod
    def create(
        cls,
        *args,
        **kwargs,
    ) -> "Image":
        assert len(args) == 1
        value = args[0]
        if isinstance(value, Path):
            return cls.from_path(value, **kwargs)
        if isinstance(value, PIL.Image):
            return cls.from_pil(value, **kwargs)
        if isinstance(value, np.ndarray):
            is_cv2 = kwargs.pop("is_cv2", False)
            if is_cv2:
                return cls.from_cv2(value, **kwargs)
            else:
                return cls.from_numpy(value, **kwargs)
        if torch.is_tensor(value):
            return cls.from_tensor(value)
        raise TypeError(f"Unsupported image type: {type(value)}")

    # ---- Basic info ---------------------------------------------------
    @property
    @jaxtyped(typechecker=None)
    def tensor(self) -> ImageTensorType:
        return self._tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def size(self) -> ImageSize:
        return ImageSize.fromtensor(self._tensor)

    @property
    def hw(self) -> tuple[int, int]:
        return self.size.hw()

    @property
    def wh(self) -> tuple[int, int]:
        return self.size.wh()

    @property
    def channels(self) -> int:
        if self._tensor.dim() == 2:
            return 1
        return int(self._tensor.shape[-3])

    @property
    def dtype(self) -> torch.dtype:
        return self._tensor.dtype

    @property
    def device(self) -> torch.device:
        return self._tensor.device

    @property
    def is_uint8(self) -> bool:
        return self._tensor.dtype == torch.uint8

    @property
    def is_bool(self) -> bool:
        return self._tensor.dtype == torch.bool

    @property
    def is_float(self) -> bool:
        return self._tensor.is_floating_point()

    @property
    def is_mask(self) -> bool:
        return self.is_bool

    def info(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "size": self.size,
            "channels": self.channels,
            "dtype": self.dtype,
            "device": self.device,
        }

    # ---- Conversions --------------------------------------------------
    def numpy(self) -> UInt8[np.ndarray, "H W *C"]:
        return to_numpy_image(self._tensor)

    def pil(self) -> PIL.Image:
        return to_pil_image(self._tensor)

    @jaxtyped(typechecker=None)
    def cv2(self) -> UInt8[np.ndarray, "H W *C"]:
        return to_cv2_image(self._tensor)

    def clone(self) -> "Image":
        return Image(self._tensor.clone())

    def to(self, *args, **kwargs) -> "Image":
        return Image(self._tensor.to(*args, **kwargs))

    # ---- Transformations ---------------------------------------------
    def to_float(self) -> "Image":
        if self.is_float:
            return self
        if self.is_mask:
            return Image(self._tensor.float())
        return Image(normalize_image(self._tensor))

    def to_uint8(self) -> "Image":
        if self.is_uint8:
            return self
        if self.is_mask:
            return Image((self._tensor * 255).to(torch.uint8))
        return Image(denormalize_image(self._tensor))

    def to_rgb(self) -> "Image":
        if self.channels == 3:
            return self
        elif self.channels == 1:
            img = self.to_uint8()._tensor
            img = img.repeat(3, 1, 1)
            return Image(img)
        else:
            raise ValueError(
                f"Cannot convert image with {self.channels} channels to RGB."
            )

    def binarize(self) -> "Image":
        return Image(binarize_image(self.to_uint8()._tensor))

    def pad_square(self, *, pad_value: int | float = 0) -> "Image":
        return Image(pad_to_square(self._tensor, pad_value=pad_value))

    def resize(self, resize: ImageResize, *, nearest: bool = False) -> "Image":
        if self.is_mask:
            return Image(resize_mask(self._tensor, resize, nearest=nearest))
        else:
            return Image(resize_image(self.to_uint8()._tensor, resize, nearest=nearest))

    def colorize(self) -> "Image":
        assert self.channels == 1
        return Image.from_cv2(cv2.applyColorMap(self.cv2(), cv2.COLORMAP_JET))

    def apply(self, fn: Callable[[ImageTensorType], ImageTensorType]) -> "Image":
        return Image(fn(self._tensor))

    @classmethod
    def blend(cls, images: list[Image], alphas: list[float] | None = None) -> "Image":
        assert len(images) > 0 and (alphas is None or len(images) == len(alphas))
        images = [img.to_rgb().to_float() for img in images]
        base = torch.zeros_like(images[0]._tensor)
        if alphas is None:
            alphas = [1.0 / len(images)] * len(images)
        for img, alpha in zip(images, alphas):
            base = base + img._tensor * alpha
        return Image.create(base)

    # ---- IO -----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pil().save(path)

    def __repr__(self) -> str:
        return (
            "Image("
            f"shape={self.shape}, dtype={self.dtype}, device={self.device}, "
            f"channels={self.channels})"
        )


@jaxtyped(typechecker=None)
@dataclass(slots=True)
class ImageBatch:
    """
    Batch image wrapper.

    Internal format:
    - Torch tensor
    - Shape: NxHxW or NxCxHxW
    - Color: RGB if color image (cv2 inputs are converted on ingest)
    """

    _tensor: ImageBatchTensorType

    def __post_init__(self) -> None:
        if self.is_float:
            assert (
                self._tensor.min() >= -0.001 and self._tensor.max() <= 1.001
            ), f"Float image tensor must be in range [0.0, 1.0]: {self._tensor.min().item()} to {self._tensor.max().item()}"
            self._tensor = torch.clamp(self._tensor, 0.0, 1.0)

    # ---- Constructors -------------------------------------------------
    @classmethod
    def from_tensor(
        cls, tensor: ImageBatchTensorType, *, clone: bool = False
    ) -> "ImageBatch":
        return cls(tensor.clone() if clone else tensor)

    @classmethod
    def create(
        cls,
        images: list[Any] | ImageBatchTensorType,
        *,
        resize: ImageResize | None = None,
        is_mask: bool = False,
        is_cv2: bool = False,
        enforce_same_shape: bool = True,
    ) -> "ImageBatch":
        if torch.is_tensor(images):
            return cls.from_tensor(images)
        if len(images) == 0:
            raise ValueError("images must be non-empty.")
        parsed: list[Image] = []
        for img in images:
            if isinstance(img, Image):
                parsed_img = img
            elif isinstance(img, Path):
                parsed_img = Image.from_path(img, resize=resize, is_mask=is_mask)
            elif isinstance(img, PIL.Image):
                parsed_img = Image.from_pil(img, resize=resize, is_mask=is_mask)
            elif isinstance(img, np.ndarray):
                parsed_img = Image.from_cv2(img) if is_cv2 else Image.from_numpy(img)
                if resize is not None:
                    parsed_img = parsed_img.resize(resize)
            elif torch.is_tensor(img):
                parsed_img = Image.from_tensor(img)
                if resize is not None:
                    parsed_img = parsed_img.resize(resize)
            else:
                raise TypeError(f"Unsupported image type: {type(img)}")
            parsed.append(parsed_img)
        shapes = {img.tensor.shape for img in parsed}
        types = {img.tensor.dtype for img in parsed}
        if len(shapes) != 1 or len(types) != 1:
            raise ValueError(
                f"All images must have the same shape and dtype, got: {shapes} and {types}"
            )
        tensor = torch.stack([img.tensor for img in parsed], dim=0)
        return cls(tensor)

    # ---- Basic info ---------------------------------------------------
    @property
    def tensor(self) -> ImageBatchTensorType:
        return self._tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def batch_size(self) -> int:
        return int(self._tensor.shape[0])

    @property
    def size(self) -> ImageSize:
        h, w = self._tensor.shape[-2:]
        return ImageSize(h=h, w=w)

    @property
    def hw(self) -> tuple[int, int]:
        return self.size.hw()

    @property
    def wh(self) -> tuple[int, int]:
        return self.size.wh()

    @property
    def channels(self) -> int:
        if self._tensor.dim() == 3:
            return 1
        return int(self._tensor.shape[1])

    @property
    def dtype(self) -> torch.dtype:
        return self._tensor.dtype

    @property
    def device(self) -> torch.device:
        return self._tensor.device

    @property
    def is_uint8(self) -> bool:
        return self._tensor.dtype == torch.uint8

    @property
    def is_bool(self) -> bool:
        return self._tensor.dtype == torch.bool

    @property
    def is_float(self) -> bool:
        return self._tensor.is_floating_point()

    @property
    def is_mask(self) -> bool:
        return self.is_bool

    def info(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "batch_size": self.batch_size,
            "size": self.size,
            "channels": self.channels,
            "dtype": self.dtype,
            "device": self.device,
        }

    # ---- Conversions --------------------------------------------------
    def numpy(self) -> UInt8[np.ndarray, "N H W *C"]:
        return np.stack([to_numpy_image(img) for img in self._tensor])

    def pil(self) -> list[PIL.Image]:
        return [to_pil_image(img) for img in self._tensor]

    def cv2(self) -> list[np.ndarray]:
        return [to_cv2_image(img) for img in self._tensor]

    def clone(self) -> "ImageBatch":
        return ImageBatch(self._tensor.clone())

    def to(self, *args, **kwargs) -> "ImageBatch":
        return ImageBatch(self._tensor.to(*args, **kwargs))

    # ---- Transformations ---------------------------------------------
    def normalize(self) -> "ImageBatch":
        if self.is_float:
            return self
        return ImageBatch(normalize_image(self._tensor))

    def denormalize(self) -> "ImageBatch":
        if self.is_uint8:
            return self
        return ImageBatch(denormalize_image(self._tensor))

    def binarize(self) -> "ImageBatch":
        return ImageBatch(binarize_image(self.denormalize()._tensor))

    def pad_square(self, *, pad_value: int | float = 0) -> "ImageBatch":
        return ImageBatch.create(
            [x.pad_square(pad_value=pad_value)._tensor for x in self]
        )

    def resize(self, resize: ImageResize) -> "ImageBatch":
        return ImageBatch.create([x.resize(resize)._tensor for x in self])

    def apply(
        self, fn: Callable[[ImageBatchTensorType], ImageBatchTensorType]
    ) -> "ImageBatch":
        return ImageBatch(fn(self._tensor))

    # ---- Batch helpers ------------------------------------------------
    def split(self) -> list[Image]:
        return [Image(t) for t in self._tensor]

    def map(self, fn: Callable[[Image], Image]) -> "ImageBatch":
        images = [fn(img) for img in self.split()]
        return ImageBatch.create(images)

    # ---- Iteration / indexing ----------------------------------------
    def __len__(self) -> int:
        return self.batch_size

    def __iter__(self):
        for i in range(self.batch_size):
            yield Image(self._tensor[i])

    def __getitem__(self, idx):
        sliced = self._tensor[idx]
        if torch.is_tensor(sliced) and sliced.dim() in (2, 3):
            return Image(sliced)
        return ImageBatch.create(sliced)

    # ---- Internal -----------------------------------------------------
    def __repr__(self) -> str:
        return (
            "ImageBatch("
            f"shape={self.shape}, dtype={self.dtype}, device={self.device}, "
            f"batch_size={self.batch_size}, channels={self.channels})"
        )


def compute_image_size(origin: ImageSize, shortest_side: int) -> ImageSize:
    old_short, old_long = min(origin.hw()), max(origin.hw())
    new_short = shortest_side
    new_long = int(old_long * (new_short / old_short))
    if origin.h < origin.w:
        return ImageSize(h=new_short, w=new_long)
    else:
        return ImageSize(h=new_long, w=new_short)


def resize_to_size(origin: ImageSize, resize: ImageResize) -> ImageSize:
    if isinstance(resize, int):
        return compute_image_size(origin, resize)
    else:
        return resize


@jaxtyped(typechecker=None)
def generate_image(
    image_path: Path, resize: ImageResize | None = None
) -> UInt8[Tensor, "C=3 H W"]:
    img = PIL.open(image_path).convert("RGB")
    if isinstance(resize, int):
        resize = compute_image_size(ImageSize.frompil(img.size), resize)
    if resize is not None and img.size != resize.pil():
        img = img.resize(resize.pil(), PIL.Resampling.BICUBIC)
    return to_tensor_image(img)


@jaxtyped(typechecker=None)
def save_image(image: Shaped[Tensor, "*C H H"], save_path: Path):
    img = to_pil_image(image)
    img.save(save_path)


@jaxtyped(typechecker=None)
def resize_image(
    image: UInt8[Tensor, "C=3 H W"], resize: ImageResize, nearest: bool = False
) -> UInt8[Tensor, "C=3 H2 W2"]:
    device = image.device
    origin = ImageSize.fromtensor(image)
    resize = resize_to_size(origin, resize)
    if origin != resize:
        img = to_pil_image(image)
        resample_mode = PIL.Resampling.NEAREST if nearest else PIL.Resampling.BICUBIC
        img = img.resize(resize.pil(), resample_mode)
        return to_tensor_image(img).to(device)
    return image


@jaxtyped(typechecker=None)
def normalize_image(
    image: UInt8[Tensor, "*C H W"],
) -> Float[Tensor, "*C H W"]:
    """将图像像素值归一化到[0, 1]范围内"""
    return image.to(torch.float32) / 255.0


@jaxtyped(typechecker=None)
def binarize_image(
    image: UInt8[Tensor, "*C H W"],
) -> Bool[Tensor, "*C H W"]:
    """将图像像素值二值化"""
    return image > 127


@jaxtyped(typechecker=None)
def denormalize_image(
    image: Float[Tensor, "*C H W"] | Bool[Tensor, "*C H W"],
) -> UInt8[Tensor, "*C H W"]:
    """将图像像素值从[0, 1]范围内反归一化到[0, 255]范围内"""
    image = torch.clip(image * 255.0, 0, 255)
    return image.to(torch.uint8)


@jaxtyped(typechecker=None)
def to_numpy_image(
    image: Shaped[Tensor, "*C H W"],
) -> UInt8[np.ndarray, "H W *C"]:
    if image.is_floating_point() or image.dtype == torch.bool:
        image = denormalize_image(image)
    else:
        assert image.dtype == torch.uint8, "Image tensor must be of type uint8."
    image_np = image.cpu().numpy()
    if len(image) == 3:
        image_np = np.transpose(image_np, (1, 2, 0))  # CHW to HWC
    return image_np


@jaxtyped(typechecker=None)
def to_pil_image(
    image: Shaped[Tensor, "*C H W"],
) -> PIL.Image:
    return PIL.fromarray(to_numpy_image(image))


@jaxtyped(typechecker=None)
def to_cv2_image(
    image: Shaped[Tensor, "*C H W"],
) -> UInt8[np.ndarray, "H W *C"]:
    """Convert a PyTorch tensor image to a CV2 image (BGR format)."""
    image_np = to_numpy_image(image)
    if len(image_np.shape) == 3:
        import cv2

        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        return image_np
    return image_np


@jaxtyped(typechecker=None)
def from_cv2_image(
    image: UInt8[np.ndarray, "H W *C"],
) -> UInt8[Tensor, "*C H W"]:
    """Convert a CV2 image (BGR format) to a PyTorch tensor image."""
    import cv2

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return to_tensor_image(image)


@jaxtyped(typechecker=None)
def to_tensor_image(
    image: PIL.Image | UInt8[np.ndarray, "H W *C"],
) -> UInt8[Tensor, "*C H W"]:
    if isinstance(image, PIL.Image):
        image = np.array(image)
        assert image.dtype == np.uint8, "Image array must be of type uint8."
    if len(image.shape) == 3:
        image = np.transpose(image, (2, 0, 1))  # HWC to CHW
    return tensor(image)


@jaxtyped(typechecker=None)
def generate_mask(
    mask_path: Path, resize: ImageResize | None = None
) -> Bool[Tensor, "H W"]:
    return to_mask(PIL.open(mask_path), resize=resize)


@jaxtyped(typechecker=None)
def to_mask(img: PIL.Image, resize: ImageResize | None = None) -> Bool[Tensor, "H W"]:
    img_mask = img.convert("L")
    img_mask = (np.array(img_mask) > 0).astype(
        np.uint8
    ) * 255  # 将图片中的掩码部分变为255，非掩码部分为0
    img_mask = PIL.fromarray(img_mask)
    # size: (W, H)
    if isinstance(resize, int):
        resize = compute_image_size(ImageSize.frompil(img_mask.size), resize)
    if resize is not None and img_mask.size != resize.pil():
        img_mask = img_mask.resize(resize.pil(), PIL.Resampling.BILINEAR)
    img_mask = np.array(img_mask)
    img_mask = img_mask > 127  # 二值化
    return torch.from_numpy(img_mask.astype(bool))


@jaxtyped(typechecker=None)
def resize_mask(
    mask: Bool[Tensor, "H W"], resize: ImageResize, nearest: bool = False
) -> Bool[Tensor, "H2 W2"]:
    device = mask.device
    origin = ImageSize.fromtensor(mask)
    resize = resize_to_size(origin, resize)
    if origin != resize:
        img_mask = to_pil_image(mask)
        resample_mode = PIL.Resampling.NEAREST if nearest else PIL.Resampling.BILINEAR
        img_mask = img_mask.resize(resize.pil(), resample_mode)
        img_mask = np.array(img_mask)
        img_mask = img_mask > 127  # 二值化
        return torch.from_numpy(img_mask.astype(bool)).to(device)
    return mask


@jaxtyped(typechecker=None)
def generate_empty_mask(image_size: ImageSize) -> Bool[Tensor, "H W"]:
    return torch.zeros(*image_size.tensor(), dtype=torch.bool)


@jaxtyped(typechecker=None)
def pad_to_square(image_tensor: Shaped[Tensor, "*C H W"], pad_value: int | float = 0):
    """
    将宽高不一致的图片 Tensor 通过零填充变成方形。

    Args:
        image_tensor (Tensor): 输入图片 Tensor，形状为 (C, H, W) 或 (H, W)。
                                     如果为 (H, W)，会自动unsqueeze(0)变为 (1, H, W)。
        pad_value (int/float): 用于填充的值，默认为 0。

    Returns:
        Tensor: 填充后的方形图片 Tensor。
    """
    if image_tensor.dim() == 2:  # 处理灰度图 (H, W)
        image_tensor = image_tensor.unsqueeze(0)  # 变为 (1, H, W)
    C, H, W = image_tensor.shape
    max_dim = max(H, W)
    pad_h = max_dim - H
    pad_w = max_dim - W
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    # 使用 torchvision.transforms.functional.pad 进行填充
    # 参数顺序为 (left, top, right, bottom)
    # 注意：F.pad 接受的参数顺序是 (padding_left, padding_top, padding_right, padding_bottom)
    # 但实际应用时，为了方便理解，通常按照 (left, right, top, bottom) 来思考
    # F.pad(input, padding, fill=0, padding_mode='constant')
    padded_tensor = F.pad(
        image_tensor,
        [pad_left, pad_top, pad_right, pad_bottom],
        fill=pad_value,
        padding_mode="constant",
    )
    if padded_tensor.shape[0] == 1:
        padded_tensor = padded_tensor.squeeze(0)  # 恢复为 (H, W)
    return padded_tensor
