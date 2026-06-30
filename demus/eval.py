from dataclasses import dataclass, field
import time
from pathlib import Path
from typing import Any, Literal, override

import numpy as np
import torch
from torch import Tensor, cdist, nn
import torch.nn.functional as F
from jaxtyping import Float, Bool, Int, jaxtyped, Shaped
import typer
from torch.utils.data import RandomSampler

from common.image_size import ImageResize, ImageSize
from common.algo import get_avg_pool_features, get_dilated_mask, pca_background_mask
from common.utils import generate_call_signature
from common import repro
from data.background import BgMaskSampleBatch
from data.cached_impl import MVTecAD, RealIAD, RealIADDevidedByAngle, VisA
from data.detection_dataset import DetectionDataset, TensorSampleBatch
from data.utils import RandomAffineConfig, Transform
from model.dinov3 import DINOv3VisionTransformer
from evaluator.detector import DetectionResult, TensorDetector
from evaluator.evaluation import evaluation_detection
from evaluator.sampler import random_sampler_getter
from model.image_normalize import DINO_NORMALIZE
from .model import InceptionResult, InceptionVit
from model.vit import VisionTransformerBase, VisionTransformerResult


@dataclass
class DeMuSConfig:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_resize: ImageResize = 518
    input_image_size: ImageSize = field(default_factory=lambda: ImageSize.square(518))
    match_scale: int = 1
    match_coord_weight: float = 0.0
    feature_layers: list[int] = field(default_factory=lambda: [5, 11, 17, 23])
    topk: int = 5
    topk_select_min: bool = False
    aggregate_top_min_max: tuple[int, int] = (0, 1)
    match_avg_pool_rs: list[int] = field(default_factory=lambda: [1])
    recog_avg_pool_rs: list[int] = field(default_factory=lambda: [1])
    cls_token: bool = False
    pca_threshold: float | None = None
    no_background_mask_categories: list[str] = field(default_factory=list)

    match_vit: VisionTransformerBase | None = None
    recog_vit: VisionTransformerBase | None = None
    share_backbone: VisionTransformerBase | None = None
    match_adapter: InceptionVit | None = None
    recog_adapter: InceptionVit | None = None
    name: str | None = None
    normalize: Any = DINO_NORMALIZE
    random_affine: RandomAffineConfig | None = None
    log_timing: bool = False


class DeMuS(nn.Module):
    def __init__(self, config: DeMuSConfig):
        super().__init__()

        self.feature_layers = config.feature_layers
        self.topk = config.topk
        self.input_H, self.input_W = config.input_image_size.hw()
        self.match_scale = config.match_scale
        if self.input_H % self.match_scale != 0 or self.input_W % self.match_scale != 0:
            raise ValueError("input_image_size must be divisible by match_scale")
        self.match_H = self.input_H // self.match_scale
        self.match_W = self.input_W // self.match_scale
        self.device = config.device
        self.config = config
        self.match_coord_weight = config.match_coord_weight

        if config.match_vit is not None and config.recog_vit is not None:
            self.enable_shared_backbone = False
            self.match_vit = config.match_vit
            self.recog_vit = config.recog_vit
            self.match_embed_dim = self.match_vit.get_embed_dim()
            self.recog_embed_dim = self.recog_vit.get_embed_dim()
            self.match_patch_size = self.match_vit.get_patch_size()
            self.recog_patch_size = self.recog_vit.get_patch_size()
        elif config.share_backbone is not None:
            self.enable_shared_backbone = True
            self.share_backbone = config.share_backbone
            self.match_adapter = config.match_adapter
            self.recog_adapter = config.recog_adapter
            self.match_embed_dim = self.recog_embed_dim = (
                self.share_backbone.get_embed_dim()
            )
            self.match_patch_size = self.recog_patch_size = (
                self.share_backbone.get_patch_size()
            )
        else:
            assert False
        if self.match_patch_size != self.recog_patch_size:
            raise ValueError("match_vit and recog_vit must share the same patch size")
        self.patch_size = self.match_patch_size
        if self.input_H % self.patch_size != 0 or self.input_W % self.patch_size != 0:
            raise ValueError("input_image_size must be divisible by patch size")
        if self.match_H % self.patch_size != 0 or self.match_W % self.patch_size != 0:
            raise ValueError("match_scale must keep match size divisible by patch size")
        self.PH = self.input_H // self.patch_size
        self.PW = self.input_W // self.patch_size
        self.P = self.PH * self.PW
        self.MPH = self.match_H // self.patch_size
        self.MPW = self.match_W // self.patch_size
        self.MP = self.MPH * self.MPW
        if self.PH % self.MPH != 0 or self.PW % self.MPW != 0:
            raise ValueError("match_scale must evenly divide patch grid")
        self.scale_h = self.PH // self.MPH
        self.scale_w = self.PW // self.MPW
        self.use_coarse_match = self.scale_h != 1 or self.scale_w != 1
        if self.match_coord_weight != 0:
            coord_dist: Float[Tensor, "MP MP"] = self._build_coord_dist()
            self.match_coord_dist: Float[Tensor, "MP MP"] = nn.Buffer(
                coord_dist, persistent=False
            )
        if self.use_coarse_match:
            fine_to_coarse, coarse_to_fine = self._build_patch_maps()
            self.fine_to_coarse: Int[Tensor, "P"] = nn.Buffer(
                fine_to_coarse, persistent=False
            )
            self.coarse_to_fine: Int[Tensor, "MP S"] = nn.Buffer(
                coarse_to_fine, persistent=False
            )
            # self.register_buffer("fine_to_coarse_map", fine_to_coarse, persistent=False)
            # self.register_buffer("coarse_to_fine_map", coarse_to_fine, persistent=False)

        self.to(self.device)

    def _build_patch_maps(self) -> tuple[Int[Tensor, "P"], Int[Tensor, "MP S"]]:
        fine_index_grid = torch.arange(self.P).view(self.PH, self.PW)
        fine_rows = torch.arange(self.PH).view(-1, 1).expand(self.PH, self.PW)
        fine_cols = torch.arange(self.PW).view(1, -1).expand(self.PH, self.PW)
        coarse_rows = fine_rows // self.scale_h
        coarse_cols = fine_cols // self.scale_w
        fine_to_coarse: Int[Tensor, "P"] = (
            coarse_rows * self.MPW + coarse_cols
        ).reshape(-1)

        coarse_to_fine_list = []
        for r in range(self.MPH):
            for c in range(self.MPW):
                block = fine_index_grid[
                    r * self.scale_h : (r + 1) * self.scale_h,
                    c * self.scale_w : (c + 1) * self.scale_w,
                ].reshape(-1)
                coarse_to_fine_list.append(block)
        coarse_to_fine: Int[Tensor, "MP S"] = torch.stack(coarse_to_fine_list, dim=0)
        return fine_to_coarse, coarse_to_fine

    def _build_coord_dist(self) -> Float[Tensor, "MP MP"]:
        range_y = torch.arange(self.MPH)
        range_x = torch.arange(self.MPW)
        grid_y, grid_x = torch.meshgrid(range_y, range_x, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2).float()
        coord_dist = torch.cdist(coords, coords, p=2)
        return coord_dist

    def _maybe_sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _timing_start(self, enabled: bool) -> float | None:
        if not enabled:
            return None
        self._maybe_sync()
        return time.perf_counter()

    def _timing_stop(self, enabled: bool, start: float | None) -> float:
        if not enabled or start is None:
            return 0.0
        self._maybe_sync()
        return time.perf_counter() - start

    def _timing_print(
        self,
        enabled: bool,
        batch_size: int,
        topk: int,
        feat_time: float,
        nn_match_time: float,
        post_time: float,
        total_time: float,
    ) -> None:
        if not enabled:
            return
        avg = total_time / max(batch_size, 1)
        print(
            "MuSc4 timing (B=%d,P=%d,L=%d,K=%d): features=%.2f ms, nn_match=%.2f ms, "
            "post=%.2f ms, total=%.2f ms (avg %.2f ms)"
            % (
                batch_size,
                self.P,
                len(self.feature_layers),
                topk,
                feat_time * 1000.0,
                nn_match_time * 1000.0,
                post_time * 1000.0,
                total_time * 1000.0,
                avg * 1000.0,
            )
        )

    def declare_context(self, axis: str, length: int):
        _: Bool[Tensor, axis] = torch.empty((length,), dtype=torch.bool)

    @dataclass
    class Result:
        scores: Float[Tensor, "B"]
        scores_pixel: Float[Tensor, "B H W"]

    @dataclass
    class DetailResult(Result):
        match_distances: Float[Tensor, "B Ref P P"]
        recog_distances: Float[Tensor, "B Ref P"]
        scores_patch: Float[Tensor, "B P"]
        match_topk_pindices: Int[Tensor, "B Ref P K"]

    @jaxtyped(typechecker=None)
    def _postprocess_features(
        self,
        result: VisionTransformerResult,
        *,
        avg_pool_r: list[int],
        grid_size: tuple[int, int] | None,
    ) -> Float[Tensor, "L N P D"]:
        features = torch.stack(result.features, dim=0)
        features = F.normalize(features, dim=-1, eps=1e-6)
        pooles = []
        for r in avg_pool_r:
            if r > 1:
                assert grid_size is not None
                pooled = get_avg_pool_features(
                    features.view(-1, *features.shape[2:]), grid_size=grid_size, r=r
                ).view(features.shape)
            else:
                pooled = features
            pooles.append(pooled)
        pooles = torch.stack(pooles, dim=0).mean(dim=0)
        return pooles

    @jaxtyped(typechecker=None)
    def _compute_match_distances(
        self,
        features: Float[Tensor, "P D"],
        ref_features: Float[Tensor, "Ref P D"],
    ) -> Float[Tensor, "Ref P P"]:
        self.declare_context("Ref", ref_features.shape[0])
        self.declare_context("P", features.shape[0])
        ref = ref_features.shape[0]
        p = features.shape[0]
        ref_features_flat: Float[Tensor, "Ref*P D"] = ref_features.reshape(
            ref * p, ref_features.shape[-1]
        )
        distances: Float[Tensor, "P Ref*P"] = cdist(features, ref_features_flat, p=2)
        distances: Float[Tensor, "P Ref P"] = distances.view(p, ref, p)
        distances: Float[Tensor, "Ref P P"] = distances.permute(1, 0, 2)
        return distances

    @jaxtyped(typechecker=None)
    def _compute_match_topk(
        self,
        features: Float[Tensor, "L P D"],
        ref_features: Float[Tensor, "L Ref P D"],
        topk: int,
    ) -> tuple[
        Float[Tensor, "Ref P P"],
        Int[Tensor, "Ref P K"],
        Float[Tensor, "Ref P K"],
    ]:
        distances_list: list[Float[Tensor, "Ref P P"]] = []
        for l in range(features.shape[0]):
            distances_l = self._compute_match_distances(features[l], ref_features[l])
            distances_list.append(distances_l)
        distances: Float[Tensor, "Ref P P"] = torch.stack(distances_list, dim=0).mean(
            dim=0
        )
        if self.match_coord_weight != 0:
            distances = distances + self.match_coord_weight * self.match_coord_dist
        topk_distances, topk_pindices = torch.topk(
            distances, k=topk, largest=False, dim=-1, sorted=True
        )
        topk_distances: Float[Tensor, "Ref P K"]
        topk_pindices: Int[Tensor, "Ref P K"]
        weights: Float[Tensor, "Ref P K"] = torch.softmax(-topk_distances, dim=-1)
        return distances, topk_pindices, weights

    @jaxtyped(typechecker=None)
    def _compute_recog_topk_distances(
        self,
        features: Float[Tensor, "L P D"],
        ref_features: Float[Tensor, "L Ref P D"],
        match_topk_pindices: Int[Tensor, "Ref P K"],
    ) -> Float[Tensor, "Ref P K"]:
        distances_list: list[Float[Tensor, "Ref P K"]] = []
        for l in range(features.shape[0]):
            ref_features_l = ref_features[l]
            indices = match_topk_pindices
            ref, p, k = indices.shape
            d = ref_features_l.shape[-1]
            indices_exp = indices.unsqueeze(-1).expand(-1, -1, -1, d)
            ref_exp = ref_features_l.unsqueeze(2).expand(-1, -1, k, -1)
            matched_ref = torch.take_along_dim(ref_exp, indices_exp, dim=1)
            query = features[l].unsqueeze(0).unsqueeze(2).expand(ref, p, k, d)
            distances_l = torch.norm(query - matched_ref, dim=-1, p=2)
            distances_list.append(distances_l)
        distances: Float[Tensor, "Ref P K"] = torch.stack(distances_list, dim=0).mean(
            dim=0
        )
        return distances

    @jaxtyped(typechecker=None)
    def _compute_recog_topk_distances_coarse(
        self,
        features: Float[Tensor, "L P D"],
        ref_features: Float[Tensor, "L Ref P D"],
        match_topk_pindices: Int[Tensor, "Ref MP K"],
    ) -> Float[Tensor, "Ref P K"]:
        assert self.use_coarse_match
        indices_coarse = self._expand_coarse_to_fine(match_topk_pindices)
        indices_fine: Int[Tensor, "Ref P K S"] = self.coarse_to_fine[indices_coarse]
        distances_list: list[Float[Tensor, "Ref P K"]] = []
        for l in range(features.shape[0]):
            ref_features_l = ref_features[l]
            ref, p, k = indices_coarse.shape
            s = self.coarse_to_fine.shape[1]
            d = ref_features_l.shape[-1]
            indices_exp = indices_fine.unsqueeze(-1).expand(ref, p, k, s, d)
            ref_exp = ref_features_l.unsqueeze(2).unsqueeze(3).expand(ref, p, k, s, d)
            matched_ref = torch.gather(ref_exp, dim=1, index=indices_exp)
            query = (
                features[l]
                .unsqueeze(0)
                .unsqueeze(2)
                .unsqueeze(3)
                .expand(ref, p, k, s, d)
            )
            distances = torch.norm(query - matched_ref, dim=-1, p=2)
            distances = distances.min(dim=-1).values
            distances_list.append(distances)
        distances: Float[Tensor, "Ref P K"] = torch.stack(distances_list, dim=0).mean(
            dim=0
        )
        return distances

    def _expand_coarse_to_fine(
        self, values: Shaped[Tensor, "_ MP *"]
    ) -> Shaped[Tensor, "_ P *"]:
        if not self.use_coarse_match:
            return values
        return values.index_select(1, self.fine_to_coarse)

    @jaxtyped(typechecker=None)
    def forward(
        self,
        pixel_values: Float[Tensor, "B 3 {self.input_H} {self.input_W}"],
        detail: bool = False,
        no_background: bool = False,
    ) -> Result:
        timing = self.config.log_timing
        t_total = self._timing_start(timing)

        self.declare_context("B", pixel_values.shape[0])
        self.declare_context("H", self.input_H)
        self.declare_context("W", self.input_W)
        self.declare_context("P", self.P)
        self.declare_context("PH", self.PH)
        self.declare_context("PW", self.PW)
        self.declare_context("MP", self.MP)
        self.declare_context("MPH", self.MPH)
        self.declare_context("MPW", self.MPW)
        self.declare_context("L", len(self.feature_layers))
        self.declare_context("D", self.match_embed_dim)

        batch_size = pixel_values.shape[0]
        t_feat = self._timing_start(timing)

        recog_pixel_values = pixel_values.to(self.device)
        match_pixel_values = recog_pixel_values
        if self.use_coarse_match:
            match_pixel_values = F.interpolate(
                recog_pixel_values,
                size=(self.match_H, self.match_W),
                mode="bilinear",
                align_corners=False,
            )
        if self.enable_shared_backbone:
            assert recog_pixel_values is match_pixel_values
            share_result = self.share_backbone(match_pixel_values, self.feature_layers)
            assert isinstance(share_result, VisionTransformerResult)
            match_result, recog_result = share_result, share_result
            if self.match_adapter is not None:
                match_result = self.match_adapter.forward_from_pretrained(
                    share_result,
                    grid_size=(self.MPH, self.MPW),
                )
            if self.recog_adapter is not None:
                recog_result = self.recog_adapter.forward_from_pretrained(
                    share_result,
                    grid_size=(self.PH, self.PW),
                )
            raw_features = share_result.features[-1]
            cls_token = recog_result.cls_token
            match_features, recog_features = (
                match_result.features,
                recog_result.features,
            )
        else:
            match_result = self.match_vit(match_pixel_values, self.feature_layers)
            assert isinstance(match_result, VisionTransformerResult)
            if isinstance(self.recog_vit, InceptionVit):
                recog_result = self.recog_vit(
                    recog_pixel_values,
                    self.feature_layers,
                    return_raw_features=self.config.pca_threshold is not None,
                )
                raw_features = recog_result.raw_features
                if raw_features is not None:
                    raw_features = raw_features[-1]
                cls_token = recog_result.cls_token
            else:
                recog_result = self.recog_vit(recog_pixel_values, self.feature_layers)
                raw_features = recog_result.features[-1]
                cls_token = recog_result.cls_token
            match_features, recog_features = (
                match_result.features,
                recog_result.features,
            )
        match_features = self._postprocess_features(
            match_result,
            avg_pool_r=self.config.match_avg_pool_rs,
            grid_size=(self.MPH, self.MPW),
        )
        recog_features = self._postprocess_features(
            recog_result,
            avg_pool_r=self.config.recog_avg_pool_rs,
            grid_size=(self.PH, self.PW),
        )

        feat_time = self._timing_stop(timing, t_feat)

        topk = min(self.topk, self.MP)
        self.declare_context("K", topk)

        if self.config.cls_token:
            assert cls_token is not None
            cls_distances: Float[Tensor, "B B"] | None = torch.cdist(
                cls_token, cls_token, p=2
            )
        else:
            cls_distances = None

        scores_list = []
        match_distances_list = []
        recog_distances_list = []
        match_topk_patch_indices_list = []
        nn_match_time = 0.0

        for i in range(batch_size):
            match_feature: Float[Tensor, "L MP D"] = match_features[:, i, ...]
            match_ref_features: Float[Tensor, "L Ref MP D"] = torch.cat(
                [match_features[:, :i, ...], match_features[:, i + 1 :, ...]], dim=1
            )
            recog_feature: Float[Tensor, "L P D"] = recog_features[:, i, ...]
            recog_ref_features: Float[Tensor, "L Ref P D"] = torch.cat(
                [recog_features[:, :i, ...], recog_features[:, i + 1 :, ...]], dim=1
            )

            t_nn = self._timing_start(timing)
            match_distances, match_topk_patch_indices, weights = (
                self._compute_match_topk(match_feature, match_ref_features, topk)
            )
            if not self.use_coarse_match:
                recog_topk_distances = self._compute_recog_topk_distances(
                    recog_feature, recog_ref_features, match_topk_patch_indices
                )
            else:
                recog_topk_distances = self._compute_recog_topk_distances_coarse(
                    recog_feature, recog_ref_features, match_topk_patch_indices
                )
            weights = self._expand_coarse_to_fine(weights)
            if not self.config.topk_select_min:
                recog_distances: Float[Tensor, "Ref P"] = torch.sum(
                    weights * recog_topk_distances, dim=-1
                )
            else:
                recog_distances: Float[Tensor, "Ref P"] = recog_topk_distances.min(
                    dim=-1
                ).values
            topmin, topmax = self.config.aggregate_top_min_max
            topmax = min(topmax, recog_distances.shape[0])
            topmin = min(topmin, topmax - 1)
            scores_i = recog_distances.topk(topmax, largest=False, dim=0).values
            if topmax - topmin == 1:
                scores_i = scores_i[topmin]
            else:
                scores_i = scores_i[topmin:].mean(dim=0)

            if cls_distances is not None:
                score_cls = torch.concat(
                    [cls_distances[i, :i], cls_distances[i, i + 1 :]], dim=0
                ).min()
                # ).mean()
                scores_i = scores_i + score_cls

            scores_list.append(scores_i)
            nn_match_time += self._timing_stop(timing, t_nn)

            if detail:
                match_distances_list.append(match_distances)
                recog_distances_list.append(recog_distances)
                match_topk_patch_indices_list.append(match_topk_patch_indices)

        t_post = self._timing_start(timing)
        scores: Float[Tensor, "B P"] = torch.stack(scores_list, dim=0)
        if self.config.pca_threshold is not None and not no_background:
            assert raw_features is not None
            pca_masks = pca_background_mask(
                raw_features, (self.PH, self.PW), threshold=self.config.pca_threshold
            )
            scores = scores * pca_masks

        scores_image_level, max_indices_image_level = torch.max(scores, dim=1)
        scores_image_level: Float[Tensor, "B"]
        max_indices_image_level: Int[Tensor, "B"]

        scores_patch: Float[Tensor, "B PH PW"] = scores.view(-1, self.PH, self.PW)
        scores_pixel: Float[Tensor, "B H W"] = torch.nn.functional.interpolate(
            scores_patch.unsqueeze(1),
            size=(self.input_H, self.input_W),
            mode="bilinear",
            align_corners=True,
        ).squeeze(1)
        post_time = self._timing_stop(timing, t_post)
        total_time = self._timing_stop(timing, t_total)
        self._timing_print(
            timing, batch_size, topk, feat_time, nn_match_time, post_time, total_time
        )
        if detail:
            return self.DetailResult(
                scores=scores_image_level,
                scores_pixel=scores_pixel,
                match_distances=torch.stack(match_distances_list, dim=0),
                recog_distances=torch.stack(recog_distances_list, dim=0),
                scores_patch=scores,
                match_topk_pindices=torch.stack(match_topk_patch_indices_list, dim=0),
            )
        return self.Result(scores_image_level, scores_pixel)

    @generate_call_signature(forward)
    def __call__(self): ...


class MuScDetector4(TensorDetector):
    def __init__(self, config: DeMuSConfig):

        self.model = DeMuS(config)

        name = "MuSc4"
        name += f"(l{'-'.join([str(l) for l in config.feature_layers])})"
        name += f"(k{config.topk})"
        if config.name is not None:
            name += f"({config.name})"
        if config.input_image_size != ImageSize.square(512):
            name += f"(res{config.input_image_size.h})"
        if config.match_scale != 1:
            name += f"(ms{config.match_scale})"
        if config.random_affine is not None:
            name += f"(affine)"
        if config.match_coord_weight != 0.0:
            name += f"(cw{config.match_coord_weight})"
        if config.aggregate_top_min_max != (0, 1):
            name += f"(t{config.aggregate_top_min_max[0]}-{config.aggregate_top_min_max[1]})"
        if len(config.match_avg_pool_rs) > 1 or config.match_avg_pool_rs[0] != 1:
            name += f"(mrs{'-'.join([str(r) for r in config.match_avg_pool_rs])})"
        if len(config.recog_avg_pool_rs) > 1 or config.recog_avg_pool_rs[0] != 1:
            name += f"(rs{'-'.join([str(r) for r in config.recog_avg_pool_rs])})"
        if config.topk_select_min:
            name += f"(tkmin)"
        if config.cls_token:
            name += "(cls)"
        if config.pca_threshold is not None:
            name += f"(bg{config.pca_threshold})"

        self.config = config
        super().__init__(name=name)

    @override
    def get_transform(self, dataset: DetectionDataset, category: str) -> Transform:
        if self.config.random_affine is not None:
            self.config.random_affine.category = category
        return Transform.create(
            resize=self.config.image_resize,
            affine=self.config.random_affine,
            center_crop=self.config.input_image_size,
            image_normalize=self.config.normalize,
        )

    def __call__(
        self,
        images: Float[torch.Tensor, "N C H W"],
        class_name: str,
        batch: TensorSampleBatch,
    ) -> DetectionResult:
        self.model.eval()
        with torch.no_grad():
            if images.shape[0] == 1:
                return DetectionResult(
                    pred_scores=torch.zeros(1, device=images.device),
                    anomaly_maps=torch.zeros(
                        1,
                        images.shape[2],
                        images.shape[3],
                        device=images.device,
                    ),
                    patch_distances=torch.zeros(1, device=images.device),
                )
            result = self.model(
                images,
                no_background=class_name in self.config.no_background_mask_categories,
            )
            patch_distances = torch.zeros_like(result.scores)
        # assert isinstance(batch, BgMaskSampleBatch)
        # bg_masks = []
        # for bg_mask in batch.bg_masks:
        #     # bg_mask = get_dilated_mask(
        #     #     Image(bg_mask).cv2(), kernel_size=30, padding=0
        #     # )
        #     bg_masks.append(bg_mask)
        # bg_masks = np.stack(bg_masks, axis=0)
        # bg_masks = torch.from_numpy(bg_masks > 0).to(self.model.device)
        # result.scores_pixel = result.scores_pixel * bg_masks
        return DetectionResult(
            pred_scores=result.scores,
            anomaly_maps=result.scores_pixel,
            patch_distances=patch_distances,
        )

    @jaxtyped(typechecker=None)
    def get_detail_result(
        self, images: Float[torch.Tensor, "N C H W"]
    ) -> DeMuS.DetailResult:
        self.model.eval()
        assert images.shape[0] >= 2
        with torch.no_grad():
            result = self.model(images, detail=True)
        assert isinstance(result, DeMuS.DetailResult)
        return result


app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    resolution: int = 512,
    batch_size: int = 4,
    topk: int = 5,
):
    repro.init(42)
    save_path = Path("results/musc4")
    config_eval = DeMuSConfig()
    config_eval.image_resize = resolution
    config_eval.input_image_size = ImageSize.square(resolution)
    config_eval.feature_layers = [5, 11, 17, 23]
    config_eval.topk = topk
    config_eval.match_vit = DINOv3VisionTransformer()
    config_eval.recog_vit = DINOv3VisionTransformer()

    detector = MuScDetector4(config_eval)
    datasets = [MVTecAD(), VisA(), RealIADDevidedByAngle()]
    for dataset in datasets:
        evaluation_detection(
            save_path,
            detector,
            dataset,
            batch_size=batch_size,
            sampler_getter=random_sampler_getter,
            save_anomaly_score=True,
        )


if __name__ == "__main__":
    app()
