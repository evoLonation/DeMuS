from abc import abstractmethod
from dataclasses import dataclass
from torch import nn, Tensor
import torch
import torch.nn.functional as F
from typing import Iterable, cast
from typing_extensions import override
from jaxtyping import Float, Int, Bool, jaxtyped

from common.algo import compute_center, get_avg_pool_features, get_patch_mask
from common.grid import get_grid_size
from common.utils import generate_call_signature
from model.adapter import InceptionAdapter, InceptionAdapterDepthwise, VisionAdapter
from model.dinov3 import DINOv3VisionTransformer
from model.vit import VisionTransformerBase, VisionTransformerResult


@dataclass
class InceptionResult(VisionTransformerResult):
    raw_features: list[Float[Tensor, "N P D"]] | None = None
    raw_cls_token: Float[Tensor, "N D"] | None = None


class InceptionVit(VisionTransformerBase):
    def __init__(
        self,
        dinov3_backbone: DINOv3VisionTransformer,
        adapter_layers: list[int] | None,
        residual: bool,
        mlp: bool,
        depthwise: bool,
        bottleneck: bool,
        cls_token: bool,
        cls_token_residual: bool,
        fix_res_scale: bool,
        init_scale: float = 0.1,
    ):
        super().__init__()
        self.vision = dinov3_backbone
        self.adapter_layers = (
            adapter_layers
            if adapter_layers is not None
            else [self.vision.get_layer_num() - 1]
        )
        # 基于 Inception Block 思想在每个 adapter_layer 出口处添加 adapter
        # 即将特征分别传入 1*1 卷积、3*3 卷积、5*5 卷积，然后拼接起来并降维
        self.output_adapters = nn.ModuleList(
            [
                (
                    (
                        VisionAdapter
                        if mlp
                        else (
                            InceptionAdapterDepthwise if depthwise else InceptionAdapter
                        )
                    )(
                        embed_dim=self.vision.get_embed_dim(),
                        residual=residual,
                        init_scale=init_scale,
                        fix_res_scale=fix_res_scale,
                        **(
                            {"use_bottleneck": bottleneck}
                            if not (depthwise or mlp)
                            else {}
                        ),
                    )
                )
                for _ in self.adapter_layers
            ]
        )
        self.mlp = mlp
        self.cls_token = cls_token
        if self.cls_token:
            self.cls_token_adapter = VisionAdapter(
                embed_dim=self.vision.get_embed_dim(),
                residual=cls_token_residual,
                init_scale=init_scale,
                fix_res_scale=fix_res_scale,
            )

    @jaxtyped(typechecker=None)
    def forward(
        self,
        pixel_values: Float[Tensor, "N 3 H W"],
        output_layers: list[int] | None = None,
        return_raw_features: bool = False,
    ) -> InceptionResult:
        if output_layers is None:
            output_layers = [self.get_layer_num() - 1]
        assert output_layers == self.adapter_layers
        result = self.vision(pixel_values=pixel_values, output_layers=output_layers)
        grid_size = get_grid_size(
            pixel_values.shape[-2:], self.vision.get_patch_size()  # type: ignore
        )
        return self.forward_from_pretrained(
            result=result,
            grid_size=grid_size,
            return_raw_features=return_raw_features,
        )

    def forward_from_pretrained(
        self,
        result: VisionTransformerResult,
        *,
        grid_size: tuple[int, int],
        return_raw_features: bool = False,
    ) -> InceptionResult:
        assert len(result.features) == len(self.output_adapters)
        features = [
            adapter(f, grid_size) if not self.mlp else adapter(f)
            for adapter, f in zip(self.output_adapters, result.features)
        ]
        adapted_cls_token = None
        if self.cls_token:
            assert result.cls_token is not None
            adapted_cls_token = self.cls_token_adapter(result.cls_token)
        return InceptionResult(
            features=features,
            cls_token=adapted_cls_token,
            raw_features=result.features if return_raw_features else None,
            raw_cls_token=result.cls_token if return_raw_features else None,
        )

    @generate_call_signature(forward)
    def __call__(self): ...

    @override
    def get_embed_dim(self) -> int:
        return self.vision.get_embed_dim()

    @override
    def get_patch_size(self) -> int:
        return self.vision.get_patch_size()

    @override
    def get_layer_num(self) -> int:
        return self.vision.get_layer_num()

    def get_trainable_parameters(self) -> Iterable[Tensor]:
        for adapter in self.output_adapters.parameters():
            yield adapter
        if self.cls_token:
            for param in self.cls_token_adapter.parameters():
                yield param


class AdaptedModel(nn.Module):
    def __init__(
        self,
        device: torch.device,
        output_layers: list[int] | None,
        residual: bool,
        mlp: bool,
        depthwise: bool,
        bottleneck: bool,
        match_candidate_size: int,
        cls_token: bool,
        cls_token_residual: bool,
        fix_res_scale: bool,
        init_res_scale: float,
    ):
        super().__init__()
        backbone = DINOv3VisionTransformer()
        self.vision = InceptionVit(
            dinov3_backbone=backbone,
            adapter_layers=output_layers,
            residual=residual,
            mlp=mlp,
            depthwise=depthwise,
            bottleneck=bottleneck,
            cls_token=cls_token,
            cls_token_residual=cls_token_residual,
            fix_res_scale=fix_res_scale,
            init_scale=init_res_scale,
        )
        self.device = device
        self.to(device)
        self.output_layers = output_layers
        self.match_candidate_size = match_candidate_size
        self.cls_token = cls_token

    def get_vit(self) -> VisionTransformerBase:
        return self.vision

    @staticmethod
    def get_shared_backbone_and_adapters(
        model1: "AdaptedModel", model2: "AdaptedModel"
    ) -> tuple[VisionTransformerBase, InceptionVit, InceptionVit]:
        assert isinstance(model1.vision.vision, DINOv3VisionTransformer) and isinstance(
            model2.vision.vision, DINOv3VisionTransformer
        )
        shared_backbone = model1.vision.vision
        model2.vision.vision = shared_backbone
        return shared_backbone, model1.vision, model2.vision

    @jaxtyped(typechecker=None)
    @classmethod
    def _compute_object_complexity(
        cls,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        mask_1: Bool[Tensor, "N P"],
        mask_2: Bool[Tensor, "N P"],
    ) -> Float[Tensor, "N"]:
        # 复杂度评分：值越低表示更可能相似，负样本权重更低
        return torch.ones(images_1.shape[0], device=images_1.device)

    @jaxtyped(typechecker=None)
    @classmethod
    def _get_match_candidates(
        cls,
        mat: Float[Tensor, "N 2 3"],
        patch_size: int,
        grid_size: tuple[int, int],
        candidate_size: int,
    ) -> tuple[Int[Tensor, "K N P"], Bool[Tensor, "K N P"]]:
        PH, PW = grid_size
        P = PH * PW
        mat_patch = mat.clone()
        mat_patch[:, :, 2] = mat_patch[:, :, 2] / patch_size

        range_y = torch.arange(PH, device=mat.device)
        range_x = torch.arange(PW, device=mat.device)
        grid_y, grid_x = torch.meshgrid(range_y, range_x, indexing="ij")
        coords: Float[Tensor, "P 2"] = (
            torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2).float()
        )
        ones = torch.ones((coords.shape[0], 1), device=coords.device)
        coords_homo = torch.cat([coords, ones], dim=-1)
        coords_B: Float[Tensor, "N P 2"] = torch.matmul(
            coords_homo, mat_patch.transpose(1, 2)
        )
        x = coords_B[..., 0]
        y = coords_B[..., 1]
        assert candidate_size >= 1
        if candidate_size % 2 == 1:
            # Odd sizes center at round(x, y).
            x0 = torch.round(x).long()
            y0 = torch.round(y).long()
            anchor = candidate_size // 2
        else:
            # Even sizes keep the old behavior anchored at floor(x, y).
            x0 = torch.floor(x).long()
            y0 = torch.floor(y).long()
            anchor = candidate_size // 2 - 1
        offsets = torch.arange(candidate_size, device=mat.device) - anchor
        offset_y, offset_x = torch.meshgrid(offsets, offsets, indexing="ij")
        offset_y: Int[Tensor, "K"] = offset_y.reshape(-1)
        offset_x: Int[Tensor, "K"] = offset_x.reshape(-1)

        cand_x: Int[Tensor, "K N P"] = x0[None, ...] + offset_x[:, None, None]
        cand_y: Int[Tensor, "K N P"] = y0[None, ...] + offset_y[:, None, None]

        candidate_valid = (cand_x >= 0) & (cand_x < PW) & (cand_y >= 0) & (cand_y < PH)
        candidate_indices = cand_y * PW + cand_x
        candidate_indices = candidate_indices.clamp(0, P - 1)
        return candidate_indices, candidate_valid

    @jaxtyped(typechecker=None)
    @classmethod
    def _get_match_circle_candidates(
        cls,
        center_1: Float[Tensor, "N 2"],
        center_2: Float[Tensor, "N 2"],
        patch_size: int,
        grid_size: tuple[int, int],
    ) -> tuple[Int[Tensor, "K N P"], Bool[Tensor, "K N P"]]:
        PH, PW = grid_size
        P = PH * PW
        N = center_1.shape[0]
        device = center_1.device
        dtype = center_1.dtype

        range_y = torch.arange(PH, device=device, dtype=dtype)
        range_x = torch.arange(PW, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(range_y, range_x, indexing="ij")
        coords = torch.stack([grid_x + 0.5, grid_y + 0.5], dim=-1).reshape(-1, 2)
        coords = coords.unsqueeze(0).expand(N, -1, -1)

        center_1 = center_1 / patch_size
        center_2 = center_2 / patch_size

        radius_1 = torch.norm(coords - center_1[:, None, :], dim=-1)
        radius_2 = torch.norm(coords - center_2[:, None, :], dim=-1)
        r1 = torch.round(radius_1).long()
        r2 = torch.round(radius_2).long()

        max_radius = int(torch.max(r1.max(), r2.max()).item())
        max_len = 0
        for n in range(N):
            counts = torch.zeros(max_radius + 1, device=device, dtype=torch.long)
            counts.scatter_add_(0, r2[n], torch.ones_like(r2[n], dtype=torch.long))
            max_len = max(max_len, int(counts.max().item()))
        K = max_len if max_len > 0 else 1

        candidate_indices = torch.zeros((K, N, P), dtype=torch.long, device=device)
        candidate_valid = torch.zeros((K, N, P), dtype=torch.bool, device=device)

        for n in range(N):
            lookup = torch.zeros((max_radius + 1, K), dtype=torch.long, device=device)
            lookup_valid = torch.zeros(
                (max_radius + 1, K), dtype=torch.bool, device=device
            )
            r2_n = r2[n]
            for r in range(max_radius + 1):
                idx = torch.nonzero(r2_n == r, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                length = min(idx.numel(), K)
                lookup[r, :length] = idx[:length]
                lookup_valid[r, :length] = True

            r1_n = r1[n].clamp(0, max_radius)
            idxs = lookup[r1_n]  # P x K
            valid = lookup_valid[r1_n]
            candidate_indices[:, n, :] = idxs.transpose(0, 1)
            candidate_valid[:, n, :] = valid.transpose(0, 1)

        return candidate_indices, candidate_valid

    @jaxtyped(typechecker=None)
    @classmethod
    def _candidate_distance_chunk(
        cls,
        feats_1: list[Float[Tensor, "N P D"]],
        feats_2: list[Float[Tensor, "N P D"]],
        match_indices: Int[Tensor, "K N P"],
        match_valids: Bool[Tensor, "K N P"],
    ) -> Float[Tensor, "K N P"]:
        L = len(feats_1)
        K, N, P = match_indices.shape
        device = feats_1[0].device
        dtype = feats_1[0].dtype
        dist_sum = torch.zeros((K, N, P), device=device, dtype=dtype)
        for f1, f2 in zip(feats_1, feats_2):
            _, _, D = f1.shape
            f2_expand = f2[None, ...].expand(K, -1, -1, -1)
            f2_gathered: Float[Tensor, "K N P D"] = f2_expand.gather(
                2, match_indices[..., None].expand(-1, -1, -1, D)
            )
            f1_expand: Float[Tensor, "1 N P D"] = f1[None, ...]
            dist = torch.norm(f1_expand - f2_gathered, dim=-1, p=2)
            dist_sum = dist_sum + dist
        dist_avg = dist_sum / L
        large = torch.full_like(dist_avg, 1e6)
        return torch.where(match_valids, dist_avg, large)

    @jaxtyped(typechecker=None)
    @classmethod
    def _min_distance_from_candidates(
        cls,
        feats_1: list[Float[Tensor, "N P D"]],
        feats_2: list[Float[Tensor, "N P D"]],
        candidate_indices: Int[Tensor, "K N P"],
        candidate_valid: Bool[Tensor, "K N P"],
        *,
        chunk_size: int = 16,
    ) -> tuple[Float[Tensor, "N P"], Int[Tensor, "N P"], Bool[Tensor, "N P"]]:
        """
        return:
        Int[Tensor, "N P"]: 是图 B 的 patch index，不是 candidate 中的 index
        """
        L = len(feats_1)
        N, P, D = feats_1[0].shape
        K = candidate_indices.shape[0]
        device = feats_1[0].device
        dtype = feats_1[0].dtype
        match_distances = torch.full((N, P), 1e6, device=device, dtype=dtype)
        match_indices = torch.zeros((N, P), device=device, dtype=torch.long)
        match_valid = torch.zeros((N, P), device=device, dtype=torch.bool)

        for k0 in range(0, K, chunk_size):
            k1 = min(k0 + chunk_size, K)
            CK = k1 - k0
            idx_chunk: Int[Tensor, f"{CK} N P"] = candidate_indices[k0:k1]
            valid_chunk: Bool[Tensor, f"{CK} N P"] = candidate_valid[k0:k1]

            dist_avg = cls._candidate_distance_chunk(
                feats_1, feats_2, idx_chunk, valid_chunk
            )
            chunk_min, chunk_min_arg = dist_avg.min(dim=0)
            chunk_min_valid = valid_chunk.gather(0, chunk_min_arg[None, ...])[0]

            better = chunk_min < match_distances
            match_distances = torch.where(better, chunk_min, match_distances)
            selected_idx = idx_chunk.gather(0, chunk_min_arg[None, ...])[0]
            match_indices = torch.where(better, selected_idx, match_indices)
            match_valid = torch.where(better, chunk_min_valid, match_valid)

        return match_distances, match_indices, match_valid

    @jaxtyped(typechecker=None)
    @classmethod
    def _get_dismatch_distance(
        cls,
        feats_1: list[Float[Tensor, "N P D"]],
        feats_2: list[Float[Tensor, "N P D"]],
        *,
        bg_mask_2: Bool[Tensor, "N P"],
        match_indices: Int[Tensor, "N P"] | None = None,
    ) -> Float[Tensor, "N P"]:
        N, P, D = feats_1[0].shape
        weights = bg_mask_2.float()
        weights_sum = weights.sum(dim=1, keepdim=True)
        fallback = weights_sum == 0
        weights = torch.where(fallback, torch.ones_like(weights), weights)
        indices = torch.multinomial(weights, num_samples=P, replacement=True)
        if match_indices is not None and P > 1:
            # Avoid sampling the matched patch for each position when possible.
            match_indices = match_indices.to(device=weights.device)
            match_indices = match_indices.clamp(0, P - 1)
            collision = indices == match_indices
            max_resample = 10
            for _ in range(max_resample):
                if not collision.any():
                    break
                rows_cols = collision.nonzero(as_tuple=False)
                rows = rows_cols[:, 0]
                cols = rows_cols[:, 1]
                weights_rows = weights[rows].clone()
                matched = match_indices[rows, cols]
                weights_rows[
                    torch.arange(weights_rows.shape[0], device=weights.device), matched
                ] = 0
                row_sum = weights_rows.sum(dim=1)
                zero = row_sum == 0
                if zero.any():
                    weights_rows[zero] = weights[rows][zero]
                new_samples = torch.multinomial(
                    weights_rows, num_samples=1, replacement=True
                ).squeeze(1)
                indices[rows, cols] = new_samples
                collision = indices == match_indices
            if collision.any():
                rows_cols = collision.nonzero(as_tuple=False)
                rows = rows_cols[:, 0]
                cols = rows_cols[:, 1]
                for i in range(rows_cols.shape[0]):
                    r = int(rows[i].item())
                    c = int(cols[i].item())
                    matched = int(match_indices[r, c].item())
                    weights_row = weights[r]
                    if weights_row.sum().item() <= 1:
                        continue
                    valid = torch.nonzero(weights_row > 0, as_tuple=False).squeeze(1)
                    alt = valid[valid != matched]
                    if alt.numel() == 0:
                        continue
                    indices[r, c] = alt[0]
        dismatch_distances_list = []
        for f1, f2 in zip(feats_1, feats_2):
            gathered = f2.gather(1, indices[..., None].expand(-1, -1, D))
            dist = torch.norm(f1 - gathered, dim=-1, p=2)
            dismatch_distances_list.append(dist)
        return torch.stack(dismatch_distances_list, dim=0).mean(dim=0)

    @jaxtyped(typechecker=None)
    def forward_match_circle(
        self,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        bg_mask_1: Bool[Tensor, "N H W"],
        bg_mask_2: Bool[Tensor, "N H W"],
    ) -> tuple[
        Float[Tensor, "N P"],
        Float[Tensor, "N P"],
        Float[Tensor, "N"],
        Bool[Tensor, "N P"],
        Bool[Tensor, "N P"],
    ]:
        result_1 = self.vision(images_1, output_layers=self.output_layers)
        result_2 = self.vision(images_2, output_layers=self.output_layers)
        feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in result_1.features]
        feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in result_2.features]
        patch_size = self.vision.get_patch_size()
        PH, PW = get_grid_size(images_1.shape[-2:], patch_size)  # type: ignore
        bg_mask_1_patch = get_patch_mask(bg_mask_1, patch_size).view(-1, PH * PW)
        bg_mask_2_patch = get_patch_mask(bg_mask_2, patch_size).view(-1, PH * PW)

        center_1 = compute_center(bg_mask_1)
        center_2 = compute_center(bg_mask_2)

        candidate_indices, candidate_valid = self._get_match_circle_candidates(
            center_1, center_2, patch_size, (PH, PW)
        )
        match_distances, match_indices, match_valid = (
            self._min_distance_from_candidates(
                feats_1, feats_2, candidate_indices, candidate_valid
            )
        )
        match_valid = match_valid & bg_mask_1_patch
        dismatch_distances = self._get_dismatch_distance(
            feats_1, feats_2, bg_mask_2=bg_mask_2_patch, match_indices=match_indices
        )
        dismatch_valid = bg_mask_1_patch
        complexity = self._compute_object_complexity(
            images_1, images_2, bg_mask_1_patch, bg_mask_2_patch
        )
        return (
            match_distances,
            dismatch_distances,
            complexity,
            match_valid,
            dismatch_valid,
        )

    @jaxtyped(typechecker=None)
    def _get_raw_candidate(
        self,
        raw_features_1: list[Float[Tensor, "N P D"]],
        raw_features_2: list[Float[Tensor, "N P D"]],
        grid_size: tuple[int, int],
    ) -> tuple[Float[Tensor, "N P"], Int[Tensor, "N P"]]:
        match_feats_1 = [
            get_avg_pool_features(f, grid_size=grid_size, r=5) for f in raw_features_1
        ]
        match_feats_2 = [
            get_avg_pool_features(f, grid_size=grid_size, r=5) for f in raw_features_2
        ]

        N, P, _ = match_feats_1[0].shape
        match_distances_list = []
        match_indices_list = []
        for n in range(N):
            dist_sum = torch.zeros((P,), device=match_feats_1[0].device)
            for f1, f2 in zip(match_feats_1, match_feats_2):
                dist: Float[Tensor, "P P"] = torch.cdist(f1[n], f2[n], p=2)
                dist_sum = dist_sum + dist
            dist_avg = dist_sum / len(match_feats_1)
            min_dist, min_idx = torch.min(dist_avg, dim=-1)
            match_distances_list.append(min_dist)
            match_indices_list.append(min_idx)
        match_distances = torch.stack(match_distances_list, dim=0)
        match_indices = torch.stack(match_indices_list, dim=0)
        return match_distances, match_indices

    @jaxtyped(typechecker=None)
    def forward_match_other(
        self,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        bg_mask_1: Bool[Tensor, "N H W"],
        bg_mask_2: Bool[Tensor, "N H W"],
        other_match_distance: bool,
    ) -> tuple[
        Float[Tensor, "N P"],
        Float[Tensor, "N P"],
        Float[Tensor, "N"],
        Bool[Tensor, "N P"],
        Bool[Tensor, "N P"],
    ]:
        results_1 = self.vision(
            images_1, output_layers=self.output_layers, return_raw_features=True
        )
        results_2 = self.vision(
            images_2, output_layers=self.output_layers, return_raw_features=True
        )
        assert results_1.raw_features is not None and results_2.raw_features is not None
        feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.features]
        feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.features]
        raw_feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.raw_features]
        raw_feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.raw_features]

        patch_size = self.vision.get_patch_size()
        PH, PW = get_grid_size(images_1.shape[-2:], patch_size)  # type: ignore
        bg_mask_1_patch = get_patch_mask(bg_mask_1, patch_size).view(-1, PH * PW)
        bg_mask_2_patch = get_patch_mask(bg_mask_2, patch_size).view(-1, PH * PW)

        match_distances, match_indices = self._get_raw_candidate(
            raw_feats_1, raw_feats_2, (PH, PW)
        )
        if other_match_distance:
            match_distances = self._candidate_distance_chunk(
                feats_1, feats_2, match_indices[None, ...], bg_mask_1_patch[None, ...]
            )[0]
        match_valid = bg_mask_1_patch
        dismatch_distances = self._get_dismatch_distance(
            feats_1,
            feats_2,
            bg_mask_2=bg_mask_2_patch,
            match_indices=match_indices,
        )
        dismatch_valid = bg_mask_1_patch
        complexity = self._compute_object_complexity(
            images_1, images_2, bg_mask_1_patch, bg_mask_2_patch
        )
        return (
            match_distances,
            dismatch_distances,
            complexity,
            match_valid,
            dismatch_valid,
        )

    @jaxtyped(typechecker=None)
    def forward_match(
        self,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        mat: Float[Tensor, "N 2 3"],
        bg_mask_1: Bool[Tensor, "N H W"],
        bg_mask_2: Bool[Tensor, "N H W"],
    ) -> tuple[
        Float[Tensor, "N P"],
        Float[Tensor, "N P"],
        Float[Tensor, "N"],
        Bool[Tensor, "N P"],
        Bool[Tensor, "N P"],
    ]:
        results_1 = self.vision(images_1, output_layers=self.output_layers)
        results_2 = self.vision(images_2, output_layers=self.output_layers)
        feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.features]
        feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.features]
        patch_size = self.vision.get_patch_size()
        PH, PW = get_grid_size(images_1.shape[-2:], patch_size)  # type: ignore
        bg_mask_1 = get_patch_mask(bg_mask_1, patch_size).view(-1, PH * PW)
        bg_mask_2 = get_patch_mask(bg_mask_2, patch_size).view(-1, PH * PW)
        candidate_indices, candidate_valid = self._get_match_candidates(
            mat, patch_size, (PH, PW), self.match_candidate_size
        )
        match_distances, match_indices, match_valid = (
            self._min_distance_from_candidates(
                feats_1, feats_2, candidate_indices, candidate_valid
            )
        )
        # 只需要保证 source 图像的 patch 是前景
        match_valid = match_valid & bg_mask_1
        dismatch_distances = self._get_dismatch_distance(
            feats_1, feats_2, bg_mask_2=bg_mask_2, match_indices=match_indices
        )
        dismatch_valid = bg_mask_1
        complexity = self._compute_object_complexity(
            images_1, images_2, bg_mask_1, bg_mask_2
        )
        # print(f"Complexity: {complexity.tolist()}")
        return (
            match_distances,
            dismatch_distances,
            complexity,
            match_valid,
            dismatch_valid,
        )

    @jaxtyped(typechecker=None)
    def forward_identify(
        self,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        mat: Float[Tensor, "N 2 3"],
        masks_1: Bool[Tensor, "N H W"],
        masks_2: Bool[Tensor, "N H W"],
        bg_mask_1: Bool[Tensor, "N H W"],
        bg_mask_2: Bool[Tensor, "N H W"],
    ) -> tuple[
        Float[Tensor, "K N P"],
        Bool[Tensor, "K N P"],
        Bool[Tensor, "K N P"],
        Float[Tensor, "N"] | None,
    ]:
        results_1 = self.vision(images_1, output_layers=self.output_layers)
        results_2 = self.vision(images_2, output_layers=self.output_layers)
        feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.features]
        feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.features]
        patch_size = self.vision.get_patch_size()
        PH, PW = get_grid_size(images_1.shape[-2:], patch_size)  # type: ignore
        bg_mask_1 = get_patch_mask(bg_mask_1, patch_size).view(-1, PH * PW)
        bg_mask_2 = get_patch_mask(bg_mask_2, patch_size).view(-1, PH * PW)
        anomaly_1 = get_patch_mask(masks_1, patch_size).view(-1, PH * PW)
        anomaly_2 = get_patch_mask(masks_2, patch_size).view(-1, PH * PW)
        candidate_indices, candidate_valid = self._get_match_candidates(
            mat, patch_size, (PH, PW), self.match_candidate_size
        )
        candidate_distance = self._candidate_distance_chunk(
            feats_1, feats_2, candidate_indices, candidate_valid
        )

        # valid = valid & bg_mask_1
        # bg_mask_2_expand = bg_mask_2.unsqueeze(0).expand_as(candidate_indices)
        # matched_bg_2 = bg_mask_2_expand.gather(2, candidate_indices)
        valid = candidate_valid & bg_mask_1.unsqueeze(0)
        anomaly_2_expand = anomaly_2.unsqueeze(0).expand_as(candidate_indices)
        matched_anomaly_2 = anomaly_2_expand.gather(2, candidate_indices)
        target = anomaly_1.unsqueeze(0) | matched_anomaly_2
        pos_mask = (~target) & valid
        neg_mask = target & valid

        if self.cls_token:
            assert results_1.cls_token is not None and results_2.cls_token is not None
            cls_token_1 = results_1.cls_token
            cls_token_2 = results_2.cls_token
            cls_token_1 = F.normalize(cls_token_1, dim=-1, eps=1e-6)
            cls_token_2 = F.normalize(cls_token_2, dim=-1, eps=1e-6)
            cls_dist = torch.norm(cls_token_1 - cls_token_2, dim=-1, p=2)
        else:
            cls_dist = None
        return candidate_distance, pos_mask, neg_mask, cls_dist

    @jaxtyped(typechecker=None)
    def forward_identify_other(
        self,
        images_1: Float[Tensor, "N 3 H W"],
        images_2: Float[Tensor, "N 3 H W"],
        masks_1: Bool[Tensor, "N H W"],
        masks_2: Bool[Tensor, "N H W"],
        bg_mask_1: Bool[Tensor, "N H W"],
        bg_mask_2: Bool[Tensor, "N H W"],
    ) -> tuple[
        Float[Tensor, "N P"],
        Bool[Tensor, "N P"],
        Bool[Tensor, "N P"],
        Float[Tensor, "N"] | None,
    ]:
        results_1 = self.vision(
            images_1, output_layers=self.output_layers, return_raw_features=True
        )
        results_2 = self.vision(
            images_2, output_layers=self.output_layers, return_raw_features=True
        )
        assert results_1.raw_features is not None and results_2.raw_features is not None
        feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.features]
        feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.features]
        raw_feats_1 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_1.raw_features]
        raw_feats_2 = [F.normalize(f, dim=-1, eps=1e-6) for f in results_2.raw_features]
        patch_size = self.vision.get_patch_size()
        PH, PW = get_grid_size(images_1.shape[-2:], patch_size)  # type: ignore
        bg_mask_1 = get_patch_mask(bg_mask_1, patch_size).view(-1, PH * PW)
        bg_mask_2 = get_patch_mask(bg_mask_2, patch_size).view(-1, PH * PW)
        anomaly_1 = get_patch_mask(masks_1, patch_size).view(-1, PH * PW)
        anomaly_2 = get_patch_mask(masks_2, patch_size).view(-1, PH * PW)
        _, match_indices = self._get_raw_candidate(raw_feats_1, raw_feats_2, (PH, PW))
        match_distance = self._candidate_distance_chunk(
            feats_1, feats_2, match_indices[None, ...], bg_mask_1[None, ...]
        )[0]

        valid = bg_mask_1
        matched_anomaly_2 = anomaly_2.gather(1, match_indices)
        target = anomaly_1 | matched_anomaly_2
        pos_mask = (~target) & valid
        neg_mask = target & valid

        if self.cls_token:
            assert results_1.cls_token is not None and results_2.cls_token is not None
            cls_token_1 = results_1.cls_token
            cls_token_2 = results_2.cls_token
            cls_token_1 = F.normalize(cls_token_1, dim=-1, eps=1e-6)
            cls_token_2 = F.normalize(cls_token_2, dim=-1, eps=1e-6)
            cls_dist = torch.norm(cls_token_1 - cls_token_2, dim=-1, p=2)
        else:
            cls_dist = None
        return match_distance, pos_mask, neg_mask, cls_dist
