from dataclasses import dataclass
from typing import overload

import numpy as np
from torch import Tensor


@dataclass
class ImageSize:
    h: int
    w: int

    @overload
    def __init__(self, h: int, w: int): ...
    @overload
    def __init__(self, wh: tuple[int, int]): ...
    @overload
    def __init__(self, hw: tuple[int, int]): ...
    @overload
    def __init__(self, pil: tuple[int, int]): ...
    @overload
    def __init__(self, square: int): ...
    @overload
    def __init__(self, array: np.ndarray): ...
    @overload
    def __init__(self, tensor: Tensor): ...

    def __init__(self, *args, **kwargs):
        if "h" in kwargs and "w" in kwargs:
            self.h = kwargs["h"]
            self.w = kwargs["w"]
        elif "wh" in kwargs:
            self.w, self.h = kwargs["wh"]
        elif "hw" in kwargs:
            self.h, self.w = kwargs["hw"]
        elif "pil" in kwargs:
            self.w, self.h = kwargs["pil"]
        elif "square" in kwargs:
            self.h = self.w = kwargs["square"]
        elif "array" in kwargs:
            size = ImageSize.fromnumpy(kwargs["array"])
            self.h = size.h
            self.w = size.w
        elif "tensor" in kwargs:
            size = ImageSize.fromtensor(kwargs["tensor"])
            self.h = size.h
            self.w = size.w
        elif len(args) == 1:
            arg = args[0]
            if isinstance(arg, np.ndarray):
                size = ImageSize.fromnumpy(arg)
                self.h = size.h
                self.w = size.w
            elif isinstance(arg, Tensor):
                size = ImageSize.fromtensor(arg)
                self.h = size.h
                self.w = size.w
            elif isinstance(arg, int):
                self.h = self.w = arg
            else:
                raise ValueError(
                    "Invalid single argument for ImageSize initialization."
                )
        else:
            raise ValueError("Invalid arguments for ImageSize initialization.")

    def hw(self) -> tuple[int, int]:
        return (self.h, self.w)

    def numpy(self) -> tuple[int, int]:
        return self.hw()

    def tensor(self) -> tuple[int, int]:
        return self.hw()

    def wh(self) -> tuple[int, int]:
        return (self.w, self.h)

    def pil(self) -> tuple[int, int]:
        return self.wh()

    @staticmethod
    def fromwh(size: tuple[int, int]) -> "ImageSize":
        return ImageSize(h=size[1], w=size[0])

    @staticmethod
    def fromhw(size: tuple[int, int]) -> "ImageSize":
        return ImageSize(h=size[0], w=size[1])

    @staticmethod
    def frompil(size: tuple[int, int]) -> "ImageSize":
        return ImageSize.fromwh(size)

    @staticmethod
    def fromnumpy(array: np.ndarray) -> "ImageSize":
        shape = array.shape
        assert 2 <= 2 <= len(shape) <= 3, "Array must be 2D or 3D."
        return ImageSize(h=shape[0], w=shape[1])

    @staticmethod
    def fromtensor(tensor: Tensor) -> "ImageSize":
        shape = tensor.shape
        assert 2 <= len(shape) <= 3, "Tensor must be 2D or 3D."
        return ImageSize(h=shape[-2], w=shape[-1])

    @staticmethod
    def square(size: int) -> "ImageSize":
        return ImageSize(h=size, w=size)

    def __str__(self) -> str:
        return f"{self.w}x{self.h}"


"""
if int, means shortest side
"""
type ImageResize = ImageSize | int
