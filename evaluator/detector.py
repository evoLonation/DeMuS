from abc import abstractmethod
from dataclasses import dataclass
from typing import Any
import numpy as np
from jaxtyping import Float, Bool
import torch
from torchvision.transforms import Compose, CenterCrop

from data.detection_dataset import DetectionDataset, TensorSampleBatch
from data.utils import ImageResize, ImageSize, MaskTransform, Transform


@dataclass
class DetectionResult:
    pred_scores: Float[torch.Tensor, "N"]
    patch_distances: Float[torch.Tensor, "N"]
    anomaly_maps: Float[torch.Tensor, "N H W"]
    other: Any = None

    @staticmethod
    def default_single(image_size: ImageSize) -> "DetectionResult":
        return DetectionResult(
            pred_scores=torch.zeros(1),
            patch_distances=torch.zeros(1),
            anomaly_maps=torch.zeros((1, *image_size.hw())),
        )


@dataclass
class DetectionGroundTruth:
    true_labels: Bool[torch.Tensor, "N"]
    true_masks: Bool[torch.Tensor, "N H W"]


class Detector:
    """
    mask_transform: 用于对原始掩码进行预处理的函数, 用于将 groundtruth 与 检测结果对齐
    """

    def __init__(self, name: str, mask_transform: MaskTransform | None):
        self._name = name
        self.mask_transform = mask_transform

    @abstractmethod
    def __call__(self, image_paths: list[str], class_name: str) -> DetectionResult:
        pass

    def get_name(self) -> str:
        return self._name


class TensorDetector:
    def __init__(self, name: str):
        self._name = name

    @abstractmethod
    def __call__(
        self,
        images: Float[torch.Tensor, "N C H W"],
        class_name: str,
        batch: TensorSampleBatch,
    ) -> DetectionResult:
        pass

    def get_name(self) -> str:
        return self._name

    @abstractmethod
    def get_transform(self, dataset: DetectionDataset, category: str) -> Transform: ...
