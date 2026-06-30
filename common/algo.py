import cv2
from jaxtyping import Float, jaxtyped, Int, Bool, UInt8
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from data.utils import ImageSize


@jaxtyped(typechecker=None)
def shift_image(
    images: Float[Tensor, "B 3 H W"],
    dx: int,
    dy: int,
) -> Float[Tensor, "B 3 H W"]:
    """
    对图像进行平移，使用反射填充处理边界
    dx: 水平方向平移（正值为右移）
    dy: 垂直方向平移（正值为下移）
    """
    # 使用 torch.nn.functional.pad 进行反射填充
    # pad 格式: (left, right, top, bottom)
    pad_left = abs(dx)
    pad_right = abs(dx)
    pad_top = abs(dy)
    pad_bottom = abs(dy)
    # 反射填充
    padded = F.pad(images, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")
    h, w = images.shape[2:4]

    shifted = padded[
        :, :, pad_top + dy : pad_top + h + dy, pad_left + dx : pad_left + w + dx
    ]
    return shifted


@jaxtyped(typechecker=None)
def aggregate_shifted_features(
    features: Float[Tensor, "X 4 P D"],
    grid_size: tuple[int, int],
) -> Float[Tensor, "X P D"]:
    X, _, D = features.shape
    PH, PW = grid_size
    feats: Float[Tensor, "X 4 PH PW D"] = features.view(X, 4, PH, PW, D)
    origin_features: Float[Tensor, "X PH PW D"] = feats[:, 0, ...].clone()
    left_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 1, 1:-1, 1:-1, :]
    right_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 1, 1:-1, 2:, :]
    up_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 2, 1:-1, 1:-1, :]
    down_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 2, 2:, 1:-1, :]
    leftup_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 3, 1:-1, 1:-1, :]
    leftdown_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 3, 2:, 1:-1, :]
    rightup_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 3, 1:-1, 2:, :]
    rightdown_features: Float[Tensor, "X PH-2 PW-2 D"] = feats[:, 3, 2:, 2:, :]
    origin_features[:, 1:-1, 1:-1, :] += (
        (left_features + right_features) / 2
        + (up_features + down_features) / 2
        + (leftup_features + leftdown_features + rightup_features + rightdown_features)
        / 4
    )
    origin_features[:, 1:-1, 1:-1, :] /= 4
    return origin_features.view(X, -1, D)


@jaxtyped(typechecker=None)
def get_avg_pool_features(
    features: Float[Tensor, "B P D"],
    grid_size: tuple[int, int],
    r: int,
) -> Float[Tensor, "B P D"]:
    if r > 1:
        assert r % 2 == 1, "r should be odd."
        PH, PW = grid_size
        B, P, D = features.shape
        feats: Float[Tensor, "B D P"] = features.permute(0, 2, 1)
        feats: Float[Tensor, "B D PH PW"] = feats.reshape(B, D, PH, PW)
        # Use avg_pool2d directly to avoid huge unfold tensors (OOM when B/D/P are large).
        feats: Float[Tensor, "B D PH PW"] = F.avg_pool2d(
            feats, kernel_size=r, stride=1, padding=r // 2
        )
        feats: Float[Tensor, "B D P"] = feats.reshape(B, D, P)
        feats: Float[Tensor, "B P D"] = feats.permute(0, 2, 1)
        return feats
    return features


# 对于每个 patch，计算其对应的 patch 与周围 4 个 patch 对应 patch 的平均距离
@jaxtyped(typechecker=None)
def compute_patch_offset_distance(
    match_pindices: Int[Tensor, "X P"],
    grid_size: tuple[int, int],
) -> Float[Tensor, "X P"]:
    _, P = match_pindices.shape
    PH, PW = grid_size

    match_indices: Int[Tensor, "X PH PW"] = match_pindices.view(-1, PH, PW)
    match_coords: Int[Tensor, "X PH PW 2"] = torch.stack(
        [match_indices // PW, match_indices % PW],
        dim=-1,
    )
    pad_coords: Int[Tensor, "X PH+2 PW+2 2"] = F.pad(
        match_coords.permute(0, 3, 1, 2),
        (1, 1, 1, 1),
        mode="replicate",
    ).permute(0, 2, 3, 1)
    neighbor_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    distance_list = []
    for dy, dx in neighbor_offsets:
        neighbor_coords = pad_coords[:, dy + 1 : dy + 1 + PH, dx + 1 : dx + 1 + PW, :]
        distance: Float[Tensor, "X PH PW"] = torch.norm(
            match_coords.float() - neighbor_coords.float(), dim=-1, p=2
        )
        distance_list.append(distance)
    distances: Float[Tensor, "X PH PW"] = torch.stack(distance_list, dim=-1).mean(
        dim=-1
    )
    distances: Float[Tensor, "X P"] = distances.view(distances.shape[0], -1)
    return distances


@jaxtyped(typechecker=None)
def get_pca_features(
    features: Float[Tensor, "N P D"],
    out_dim: int,
    min_max_normalize: bool = False,
) -> Float[Tensor, "N P out_dim"]:
    """
    使用PCA降维特征
    Args:
        features: [N, P, D] 特征矩阵
        out_dim: 降维后的维度
    Returns:
        pca_features: [N, P, out_dim] 降维后的特征矩阵
    """
    # PCA降维
    features_centered = features - features.mean(dim=1, keepdim=True)
    U, S, V = torch.pca_lowrank(features_centered, q=out_dim, niter=20)
    pca_features: Float[Tensor, "N P out_dim"] = torch.matmul(
        features_centered, V
    )  # [N, P, out_dim]
    if min_max_normalize:
        min_features = pca_features.amin(dim=(1, 2), keepdim=True)
        max_features = pca_features.amax(dim=(1, 2), keepdim=True)
        pca_features = (pca_features - min_features) / (max_features - min_features)
    return pca_features


@jaxtyped(typechecker=None)
def pca_background_mask(
    features: Float[Tensor, "N P D"],
    grid_size: tuple[int, int],
    threshold: float | list[float] = 0.5,
) -> Bool[Tensor, "N P"]:
    """
    使用PCA进行背景检测，返回背景掩码
    Args:
        features: [N, P, D] 特征矩阵
    Returns:
        background_mask: [N, P] 布尔型背景掩码, True表示前景
    """
    # PCA降至1维
    pca_features: Float[Tensor, "N P 1"] = get_pca_features(
        features, out_dim=1, min_max_normalize=True
    )

    pca_features_hw = pca_features.view(-1, *grid_size)  # [N, H, W]
    pca_edge_feats = torch.cat(
        [
            pca_features_hw[:, 0, :],
            pca_features_hw[:, -1, :],
            pca_features_hw[:, :, 0],
            pca_features_hw[:, :, -1],
        ],
        dim=1,
    )  # [N, H*2 + W*2]

    # threshold background
    if isinstance(threshold, list):
        threshold_ = torch.tensor(threshold, device=features.device).unsqueeze(1)
    else:
        threshold_ = threshold
    pca_high_nums = (pca_edge_feats > threshold_).sum(dim=1)  # [N]
    pca_low_nums = (pca_edge_feats <= 1 - threshold_).sum(dim=1)  # [N]
    pca_reverse_mask = pca_high_nums > pca_low_nums  # [N]
    if pca_reverse_mask.any():
        print(f"Reversing PCA features for {pca_reverse_mask.sum().item()} samples.")
    pca_features[pca_reverse_mask] = 1 - pca_features[pca_reverse_mask]

    background_mask: Bool[Tensor, "N P"] = pca_features[:, :, 0] > threshold_

    return background_mask


@jaxtyped(typechecker=None)
def get_patch_mask(
    mask: Bool[Tensor, "*C H W"],
    patch_size: int,
) -> Bool[Tensor, "*C PH PW"]:
    batched = True
    if len(mask.shape) == 2:
        batched = False
        mask = mask.unsqueeze(0)
    patch_mask = (
        F.max_pool2d(
            mask.unsqueeze(1).float(),
            kernel_size=patch_size,
            stride=patch_size,
        )
        .squeeze(1)
        .bool()
    )
    if not batched:
        patch_mask = patch_mask.squeeze(0)
    return patch_mask


@jaxtyped(typechecker=None)
def compute_center(mask: Bool[Tensor, "N H W"]) -> Float[Tensor, "N 2"]:
    N, H, W = mask.shape
    mask_f = mask.float()
    ys = torch.arange(H, device=mask.device, dtype=mask_f.dtype)
    xs = torch.arange(W, device=mask.device, dtype=mask_f.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid_x = grid_x.unsqueeze(0)
    grid_y = grid_y.unsqueeze(0)
    total = mask_f.sum(dim=(1, 2))
    safe_total = torch.where(total == 0, torch.ones_like(total), total)
    center_x = (mask_f * grid_x).sum(dim=(1, 2)) / safe_total
    center_y = (mask_f * grid_y).sum(dim=(1, 2)) / safe_total
    fallback_x = (W - 1) / 2.0
    fallback_y = (H - 1) / 2.0
    center_x = torch.where(total == 0, torch.full_like(center_x, fallback_x), center_x)
    center_y = torch.where(total == 0, torch.full_like(center_y, fallback_y), center_y)
    return torch.stack([center_x, center_y], dim=-1)


@jaxtyped(typechecker=None)
def get_dilated_mask(
    mask_cv2: UInt8[np.ndarray, "H W"], *, padding: int, kernel_size: int
) -> UInt8[np.ndarray, "H W"]:
    padding_mask_cv2 = cv2.copyMakeBorder(
        mask_cv2, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=0
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated_mask = cv2.dilate(padding_mask_cv2, kernel, iterations=1)
    return dilated_mask
