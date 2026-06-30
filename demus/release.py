"""Load released DeMuS weights and build a ready-to-use detector.

The released weight files contain only the trainable adapter parameters plus a
metric summary; the frozen DINOv3 backbone is loaded separately (see README and
the DINOV3_REPO_DIR / DINOV3_WEIGHTS_DIR environment variables).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from demus.eval import DeMuSConfig, MuScDetector4
from demus.model import AdaptedModel
from common.image_size import ImageSize
from train.checkpoint import load_model_dynamic_state_dict


def _build_adapter_model(device: torch.device, residual: bool) -> AdaptedModel:
    model = AdaptedModel(
        device=device,
        output_layers=[5, 11, 17, 23],
        residual=residual,
        mlp=False,
        depthwise=False,
        bottleneck=True,
        match_candidate_size=2,
        cls_token=False,
        cls_token_residual=True,
        fix_res_scale=True,
        init_res_scale=0.05,
    )
    for param in model.parameters():
        param.requires_grad = False
    for param in model.vision.get_trainable_parameters():
        param.requires_grad = True
    return model


def load_detector(
    weight_path: str | Path,
    *,
    resolution: int = 512,
    topk: int = 3,
    device: str = "cuda",
) -> MuScDetector4:
    """Build a MuScDetector4 from a released DeMuS weight file."""
    dev = torch.device(device)
    payload: dict[str, Any] = torch.load(Path(weight_path), map_location="cpu", weights_only=False)

    def _residual(state: dict[str, torch.Tensor]) -> bool:
        return any(k.endswith("res_scale") for k in state)

    match_model = _build_adapter_model(dev, _residual(payload["match_state_dict"]))
    identify_model = _build_adapter_model(dev, _residual(payload["identify_state_dict"]))
    load_model_dynamic_state_dict(match_model, payload["match_state_dict"])
    load_model_dynamic_state_dict(identify_model, payload["identify_state_dict"])

    backbone, match_adapter, identify_adapter = (
        AdaptedModel.get_shared_backbone_and_adapters(match_model, identify_model)
    )
    config = DeMuSConfig(
        device=dev,
        image_resize=resolution,
        input_image_size=ImageSize.square(resolution),
        feature_layers=[5, 11, 17, 23],
        topk=topk,
        share_backbone=backbone,
        match_adapter=match_adapter,
        recog_adapter=identify_adapter,
    )
    return MuScDetector4(config)
