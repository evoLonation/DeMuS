import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from jaxtyping import Float, jaxtyped

from common.utils import generate_call_signature
from data.utils import Transform
from .image_normalize import DINO_NORMALIZE
from .vit import VisionTransformerBase, VisionTransformerResult


# DINOv3 weights and the DINOv3 repository are NOT bundled with this project.
# Obtain them from the official release (https://github.com/facebookresearch/dinov3),
# then point these environment variables at your local copies:
#   DINOV3_REPO_DIR    -> the cloned DINOv3 repository (used as a torch.hub local source)
#   DINOV3_WEIGHTS_DIR -> the directory holding the downloaded DINOv3 *.pth checkpoints
def _dinov3_repo_dir() -> Path:
    repo_dir = os.environ.get("DINOV3_REPO_DIR")
    if repo_dir is None:
        raise RuntimeError(
            "DINOV3_REPO_DIR is not set. Clone the DINOv3 repository from "
            "https://github.com/facebookresearch/dinov3 and set DINOV3_REPO_DIR "
            "to its path."
        )
    return Path(repo_dir).expanduser().resolve()


def _dinov3_weights_dir() -> Path:
    weights_dir = os.environ.get("DINOV3_WEIGHTS_DIR")
    if weights_dir is None:
        raise RuntimeError(
            "DINOV3_WEIGHTS_DIR is not set. Download the DINOv3 pretrained "
            "weights from the official release and set DINOV3_WEIGHTS_DIR to the "
            "directory that contains them."
        )
    return Path(weights_dir).expanduser()


class DINOv3VisionTransformer(VisionTransformerBase):
    def __init__(
        self,
        model_name: str = "dinov3_vitl16",
    ):
        super().__init__()
        self.model_name = model_name

        if model_name == "dinov3_vitl16":
            weight_name = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
            self.patch_size = 16
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        # Load the pretrained DINOv3 model from a local torch.hub source.
        self.model: Any = torch.hub.load(
            str(_dinov3_repo_dir()),
            model_name,
            source="local",
            weights=str(_dinov3_weights_dir() / weight_name),
        )

    @jaxtyped(typechecker=None)
    def forward(
        self,
        pixel_values: Float[torch.Tensor, "N C H W"],
        output_layers: list[int] | None = None,
    ) -> VisionTransformerResult:
        # 如果未指定 output_layers，返回最后一层
        if output_layers is None:
            output_layers = [self.get_layer_num() - 1]

        # 使用 get_intermediate_layers 获取指定层的输出
        # output_layers: 层索引列表，0 表示第一个 transformer block
        results = self.model.get_intermediate_layers(
            pixel_values, n=output_layers, return_class_token=True
        )
        features_list = [x[0] for x in results]
        cls_token = results[-1][1]

        return VisionTransformerResult(
            features=features_list,
            cls_token=cls_token,
        )

    @generate_call_signature(forward)
    def __call__(self): ...

    def get_embed_dim(self) -> int:
        # 根据模型名称返回嵌入维度
        if self.model_name == "dinov3_vitl16":
            return 1024
        else:
            raise ValueError(f"Unsupported model_name: {self.model_name}")

    def get_patch_size(self) -> int:
        return self.patch_size

    def get_layer_num(self) -> int:
        return self.model.n_blocks
