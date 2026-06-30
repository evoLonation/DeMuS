from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence, override
import math
import cv2
import numpy as np
import h5py
from jaxtyping import Bool, jaxtyped, Float, UInt8
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
from torchvision.transforms import Compose, CenterCrop

from data.sam import get_image_product_mask_by_box
from common import repro
from common.algo import get_patch_mask, get_pca_features, pca_background_mask
from common.grid import get_cropped_grid_size
from common.image_tool import aggregate_images
from common.utils import h5reader, h5writer
from data.base import Dataset, DatasetOverrideGetItem
from data.cached_impl import MVTecAD, VisA
from data.detection_dataset import (
    DetectionDataset,
    MixinSampleHelper,
    TensorSample,
    TensorSampleBatch,
)
from common.image import Image, ImageBatch, resize_mask
from data.origin import OriginDataset, OriginSampleBatch
from data.utils import ImageResize, ImageSize, Transform
from model.dinov3 import DINOv3VisionTransformer
from model.image_normalize import CLIP_NORMALIZE, DINO_NORMALIZE
from model.openclip import create_vision_transformer


@dataclass
class BgMaskSample_(MixinSampleHelper):
    bg_mask: Bool[Tensor, "H W"]

    @jaxtyped(typechecker=None)
    @override
    @classmethod
    def mixin_collate_fn(
        cls, mixin_batch: Sequence["BgMaskSample_"], origin_batch
    ) -> "BgMaskSampleBatch_":
        bg_masks = torch.stack([sample.bg_mask for sample in mixin_batch], dim=0)
        return BgMaskSampleBatch_(bg_masks=bg_masks)


@dataclass
class BgMaskSampleBatch_:
    bg_masks: Bool[Tensor, "B H W"]


@dataclass
class CategoryBgMaskConfig:
    """
    check_pca_overlap: 计算 SAM 与 PCA 重叠部分占 PCA 面积的比例，取最高
    check_pca_coverage: 计算 SAM 与 PCA 重叠部分占 SAM 面积的比例，取最高
    """

    threshold: float
    exclude_samples: list[int] = field(default_factory=list)
    sample_negative_points: bool = False
    sample_positive_points: bool = False
    check_pca_overlap: bool = False
    check_pca_coverage: bool = False
    fill_holes: bool = False
    positive_center_side: int | tuple[int, int] = 64
    num_negative_points: int = 5
    num_positive_points: int = 5
    pca_box_add_margin: int = 0


if TYPE_CHECKING:

    class BgMaskSample(TensorSample, BgMaskSample_): ...

    class BgMaskSampleBatch(TensorSampleBatch, BgMaskSampleBatch_): ...

else:
    BgMaskSample = BgMaskSample_
    BgMaskSampleBatch = BgMaskSampleBatch_


class BgMaskDataset(DetectionDataset):
    category_configs: dict[str, CategoryBgMaskConfig]
    cache_dir: Path = Path("data_cache/bg_masks")
    mask_view_dir: Path = Path("results_analysis/bg_mask_view")
    pca_mask_view_dir: Path = Path("results_analysis/pca_mask_view")
    pca_view_dir: Path = Path("results_analysis/pca_view")
    pca_rgb_view_dir: Path = Path("results_analysis/pca_rgb_view")
    cache_base_resize: ImageResize | None = 512

    def __init__(self, base_dataset: DetectionDataset):
        self._base_dataset = base_dataset

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_dataset, name)

    @abstractmethod
    def postprocess_sam_mask(
        self,
        *,
        category: str,
        index: int,
        sam_mask: Bool[Tensor, "H W"],
        pca_mask: Bool[Tensor, "H W"],
    ) -> Bool[Tensor, "H W"]:
        raise NotImplementedError

    @staticmethod
    def _sample_center_points(
        H: int,
        W: int,
        *,
        side: int | tuple[int, int],
        num_points: int,
    ) -> list[tuple[int, int]]:
        if num_points <= 0:
            return []
        if isinstance(side, int):
            side_h = side_w = side
        else:
            side_h, side_w = side
        side_h = max(1, min(side_h, H))
        side_w = max(1, min(side_w, W))
        half_h = side_h // 2
        half_w = side_w // 2
        cx, cy = W // 2, H // 2
        x0 = max(0, cx - half_w)
        x1 = min(W - 1, cx + half_w)
        y0 = max(0, cy - half_h)
        y1 = min(H - 1, cy + half_h)
        if num_points == 1:
            return [(cx, cy)]
        grid = int(math.ceil(math.sqrt(num_points)))
        xs = torch.linspace(x0, x1, grid)
        ys = torch.linspace(y0, y1, grid)
        points = [(int(x.item()), int(y.item())) for y in ys for x in xs]
        return points[:num_points]

    @staticmethod
    def _sample_negative_points(
        pca_mask: Bool[Tensor, "H W"],
        *,
        num_points: int,
    ) -> list[tuple[int, int]]:
        if num_points <= 0:
            return []
        background = (~pca_mask).nonzero(as_tuple=False)
        if background.numel() == 0:
            return []
        if background.shape[0] > num_points:
            indices = torch.randperm(background.shape[0])[:num_points]
            background = background[indices]
        return [(int(x.item()), int(y.item())) for y, x in background]

    @staticmethod
    def _fill_holes(mask: Bool[Tensor, "H W"]) -> Bool[Tensor, "H W"]:
        mask_np = (mask.cpu().numpy().astype(np.uint8)) * 255
        h, w = mask_np.shape
        flood = mask_np.copy()
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 255)
        flood_inv = cv2.bitwise_not(flood)
        filled = mask_np | flood_inv  # type: ignore
        return torch.from_numpy(filled > 0)

    @override
    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        base_tensor_dataset = self._base_dataset.get_tensor(category, transform)
        base_size = self._base_dataset.get_image_size(
            category, Transform.create(resize=transform.resize)
        )
        if hasattr(self, "cache_base_resize"):
            cache_resize = self.cache_base_resize
        else:
            cache_resize = transform.resize
        cache_size = self._base_dataset.get_image_size(
            category, Transform.create(resize=cache_resize)
        )

        def get_item(idx: int) -> TensorSample:
            base_sample = base_tensor_dataset[idx]
            if category not in self.category_configs:
                bg_mask = torch.ones(base_size.hw(), dtype=torch.bool)
            else:
                with h5reader(self.get_bg_mask_h5_path(category, cache_resize)) as h5f:
                    bg_masks = h5f["bg_masks"]
                    bg_mask = torch.from_numpy(bg_masks[idx])  # type: ignore
                    if cache_size != base_size:
                        bg_mask = resize_mask(bg_mask, base_size)
            bg_mask = transform.apply_mask_after_resize(bg_mask, idx)
            return base_sample.mixin(BgMaskSample_(bg_mask))

        return DatasetOverrideGetItem(base_tensor_dataset, get_item)

    def get_bg_mask_h5_path(self, category: str, resize: ImageResize | None) -> Path:
        return (
            self.cache_dir
            / self.get_name()
            / (str(resize) if resize is not None else "default")
            / f"{category}.h5"
        )

    def iterate_data_with_feat(
        self,
        category: str,
        resize: ImageResize | None,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
        batch_size: int = 16,
        use_clip: bool = False,
    ) -> tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        int,
        Iterable[tuple[TensorSampleBatch, Float[Tensor, "B P D"]]],
    ]:
        origin_dataset = OriginDataset(self._base_dataset)
        tensor_data = origin_dataset.get_tensor(
            category,
            Transform.create(
                resize=resize,
                image_normalize=DINO_NORMALIZE if not use_clip else CLIP_NORMALIZE,
            ),
        )
        if use_clip:
            dinov3 = create_vision_transformer(image_size=ImageSize.square(518))
        else:
            dinov3 = DINOv3VisionTransformer()
        dinov3 = dinov3.to(device)
        dinov3.eval()
        patch_size = dinov3.get_patch_size()
        H, W = ImageSize(tensor_data[0].image).hw()
        (PH, PW), (Cropped_H, Cropped_W) = get_cropped_grid_size(
            image_size=(H, W), patch_size=patch_size
        )
        if use_clip:
            dinov3 = create_vision_transformer(
                image_size=ImageSize.fromhw((Cropped_H, Cropped_W))
            )
            dinov3 = dinov3.to(device)
            dinov3.eval()
        dataloader = TensorSample.get_dataloader(
            tensor_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
        )

        def iter_data():
            for batch in tqdm(dataloader):
                images = batch.images
                images = images.to(device)
                # 如果长宽不满足patch size的整数倍，则进行剔除
                images = images[:, :, :Cropped_H, :Cropped_W]
                with torch.no_grad():
                    feats = dinov3(pixel_values=images).features[-1]
                    if use_clip:
                        feats = dinov3.project_patches(feats)  # type: ignore[attr-defined]
                        feats = F.normalize(feats, dim=-1)
                B, P, D = feats.shape
                yield batch, feats

        return (H, W), (Cropped_H, Cropped_W), (PH, PW), patch_size, iter_data()

    def cache_bg_masks(
        self,
        category: str,
        resize: ImageResize | None,
        batch_size: int = 16,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
    ) -> None:
        output_h5_path = self.get_bg_mask_h5_path(category, resize)
        if output_h5_path.exists():
            print(f"Background masks for category {category} already cached.")
            # return
        mask_view_dir = self.mask_view_dir / self.get_name() / category
        pca_mask_view_dir = self.pca_mask_view_dir / self.get_name() / category
        pca_view_dir = self.pca_view_dir / self.get_name() / category
        output_h5_path.parent.mkdir(parents=True, exist_ok=True)
        mask_view_dir.mkdir(parents=True, exist_ok=True)
        pca_mask_view_dir.mkdir(parents=True, exist_ok=True)
        pca_view_dir.mkdir(parents=True, exist_ok=True)
        config = self.category_configs[category]
        threshold = config.threshold
        exclude_samples = set(config.exclude_samples)
        sam_mask_list = []
        (H, W), (Cropped_H, Cropped_W), (PH, PW), patch_size, iter = (
            self.iterate_data_with_feat(
                category, resize=resize, device=device, batch_size=batch_size
            )
        )
        for i, (batch, feats) in enumerate(iter):
            batch = batch.mixin()
            assert isinstance(batch, OriginSampleBatch)
            pca_feats = get_pca_features(feats, out_dim=1, min_max_normalize=True)
            # generate pca maps view
            pca_maps = pca_feats.view(-1, PH, PW)
            pca_maps = F.interpolate(
                pca_maps.unsqueeze(1), size=(Cropped_H, Cropped_W), mode="nearest"
            ).squeeze(1)
            pca_maps = F.pad(
                pca_maps,
                (0, W - Cropped_W, 0, H - Cropped_H),
                mode="constant",
                value=0.0,
            )
            pca_view = [Image.from_tensor(x).colorize() for x in pca_maps]
            pca_view = [
                Image.from_tensor((x.tensor * 0.7 + y * 0.3).to(torch.uint8)).resize(
                    256
                )
                for x, y in zip(pca_view, batch.origin_images)
            ]
            aggregate_images(pca_view, cols=4).save(pca_view_dir / f"{i}.png")
            # generate pca mask view
            pca_masks = pca_background_mask(feats, (PH, PW), threshold=threshold)
            pca_masks = pca_masks.view(-1, PH, PW) | get_patch_mask(
                batch.masks.to(device)[:, :Cropped_H, :Cropped_W], patch_size=patch_size
            )
            pca_masks = (
                F.interpolate(
                    pca_masks.unsqueeze(1).float(),
                    size=(Cropped_H, Cropped_W),
                    mode="nearest",
                )
                .squeeze(1)
                .bool()
            )
            pca_masks = F.pad(
                pca_masks,
                (0, W - Cropped_W, 0, H - Cropped_H),
                mode="constant",
                value=False,
            )
            pca_masks_cpu = pca_masks.cpu()
            pca_mask_view = [Image.from_tensor(x).colorize() for x in pca_masks_cpu]
            pca_mask_view = [
                Image.from_tensor((x.tensor * 0.7 + y * 0.3).to(torch.uint8)).resize(
                    256
                )
                for x, y in zip(pca_mask_view, batch.origin_images)
            ]
            aggregate_images(pca_mask_view, cols=4).save(pca_mask_view_dir / f"{i}.png")
            # generate sam masks
            rows_any = pca_masks_cpu.any(dim=2)
            cols_any = pca_masks_cpu.any(dim=1)
            valid = rows_any.any(dim=1) & cols_any.any(dim=1)
            rows_any_f = rows_any.float()
            cols_any_f = cols_any.float()
            y_min = rows_any_f.argmax(dim=1)
            y_max = (H - 1) - rows_any_f.flip(1).argmax(dim=1)
            x_min = cols_any_f.argmax(dim=1)
            x_max = (W - 1) - cols_any_f.flip(1).argmax(dim=1)
            if not valid.all():
                x_min = torch.where(valid, x_min, torch.zeros_like(x_min))
                y_min = torch.where(valid, y_min, torch.zeros_like(y_min))
                x_max = torch.where(valid, x_max, torch.full_like(x_max, W - 1))
                y_max = torch.where(valid, y_max, torch.full_like(y_max, H - 1))
            x_min -= config.pca_box_add_margin
            y_min -= config.pca_box_add_margin
            x_max += config.pca_box_add_margin
            y_max += config.pca_box_add_margin
            boxes = torch.stack([x_min, y_min, x_max, y_max], dim=1).cpu()
            sam_masks = []
            for j, (image, box) in enumerate(zip(batch.origin_images, boxes)):
                global_idx = i * batch_size + j
                if global_idx in exclude_samples:
                    sam_masks.append(torch.ones((H, W), dtype=torch.bool))
                    continue
                input_points: list[tuple[int, int]] = []
                input_labels: list[int] = []
                if config.sample_positive_points:
                    pos_points = self._sample_center_points(
                        H,
                        W,
                        side=config.positive_center_side,
                        num_points=config.num_positive_points,
                    )
                    input_points.extend(pos_points)
                    input_labels.extend([1] * len(pos_points))
                if config.sample_negative_points:
                    neg_points = self._sample_negative_points(
                        pca_masks_cpu[j],
                        num_points=config.num_negative_points,
                    )
                    input_points.extend(neg_points)
                    input_labels.extend([0] * len(neg_points))
                sam_mask = get_image_product_mask_by_box(
                    Image.create(image).to_float().tensor,
                    tuple(map(int, box.tolist())),  # type: ignore
                    input_points=input_points if input_points else None,
                    input_labels=input_labels if input_labels else None,
                    pca_mask=(
                        pca_masks_cpu[j]
                        if (config.check_pca_overlap or config.check_pca_coverage)
                        else None
                    ),
                    check_pca_overlap=config.check_pca_overlap,
                    check_pca_coverage=config.check_pca_coverage,
                    log_prefix=f"{self.get_name()} {category} idx={global_idx}",
                )
                if config.fill_holes:
                    sam_mask = self._fill_holes(sam_mask)
                sam_mask = self.postprocess_sam_mask(
                    category=category,
                    index=global_idx,
                    sam_mask=sam_mask,
                    pca_mask=pca_masks_cpu[j],
                )
                sam_mask = sam_mask | batch.masks[j].cpu()
                sam_masks.append(sam_mask)
            sam_masks_view = [Image.from_tensor(x).colorize() for x in sam_masks]
            sam_masks_view = [
                Image.from_tensor((x.tensor * 0.7 + y * 0.3).to(torch.uint8)).resize(
                    256
                )
                for x, y in zip(sam_masks_view, batch.origin_images)
            ]
            aggregate_images(sam_masks_view, cols=4).save(mask_view_dir / f"{i}.png")
            sam_masks = torch.stack(sam_masks, dim=0)
            sam_mask_list.append(sam_masks)
        sam_mask_list = torch.cat(sam_mask_list, dim=0)
        with h5writer(output_h5_path) as h5f:
            h5f.create_dataset(
                "bg_masks", data=sam_mask_list.cpu().numpy(), chunks=True
            )

    def generate_pca_rgb_views(
        self,
        category: str,
        resize: ImageResize | None,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
        use_clip: bool = False,
    ) -> None:
        if use_clip:
            pca_rgb_view_dir = self.pca_rgb_view_dir.parent / (
                self.pca_rgb_view_dir.name + "_clip"
            )
        else:
            pca_rgb_view_dir = self.pca_rgb_view_dir
        output_view_dir = pca_rgb_view_dir / self.get_name() / category
        output_view_dir.mkdir(parents=True, exist_ok=True)
        (H, W), (Cropped_H, Cropped_W), (PH, PW), patch_size, iter = (
            self.iterate_data_with_feat(
                category, resize=resize, device=device, use_clip=use_clip
            )
        )
        for i, (batch, feats) in enumerate(tqdm(iter)):
            batch = batch.mixin()
            assert isinstance(batch, OriginSampleBatch)
            pca_feats = get_pca_features(feats, out_dim=3, min_max_normalize=True)
            pca_rgb_maps = pca_feats.view(-1, PH, PW, 3).permute(0, 3, 1, 2)
            pca_rgb_maps = F.interpolate(
                pca_rgb_maps,
                size=(Cropped_H, Cropped_W),
                mode="nearest",
            )
            pca_rgb_maps = F.pad(
                pca_rgb_maps,
                (0, W - Cropped_W, 0, H - Cropped_H),
                mode="constant",
                value=0.0,
            )
            pca_rgb_maps = ImageBatch.create(pca_rgb_maps)
            origin_images = ImageBatch.create(batch.origin_images.to(device))
            pca_rgb_view = [
                Image.create((x.to_float().tensor * 0.7 + y.to_float().tensor * 0.3))
                for x, y in zip(pca_rgb_maps, origin_images)
            ]
            pca_rgb_view = [x.resize(256) for x in pca_rgb_view]
            aggregate_images(pca_rgb_view, cols=4).save(output_view_dir / f"{i}.png")


class MVTecADWithBgMask(BgMaskDataset):
    category_configs: dict[str, CategoryBgMaskConfig] = {
        "bottle": CategoryBgMaskConfig(threshold=0.5),
        "cable": CategoryBgMaskConfig(threshold=0.5, fill_holes=True),
        "capsule": CategoryBgMaskConfig(threshold=0.5, sample_positive_points=True),
        "hazelnut": CategoryBgMaskConfig(threshold=0.5),
        "metal_nut": CategoryBgMaskConfig(threshold=0.5),
        "pill": CategoryBgMaskConfig(threshold=0.5, sample_positive_points=True),
        "screw": CategoryBgMaskConfig(
            threshold=0.6,
            check_pca_coverage=True,
            pca_box_add_margin=5,
            fill_holes=True,
        ),
        "toothbrush": CategoryBgMaskConfig(threshold=0.5),
        "transistor": CategoryBgMaskConfig(
            threshold=0.5, exclude_samples=[92, 93], fill_holes=True
        ),
    }

    def __init__(self):
        super().__init__(MVTecAD())

    def postprocess_sam_mask(
        self,
        *,
        category: str,
        index: int,
        sam_mask: Bool[Tensor, "H W"],
        pca_mask: Bool[Tensor, "H W"],
    ) -> Bool[Tensor, "H W"]:
        return sam_mask


class VisAWithBgMask(BgMaskDataset):
    category_configs: dict[str, CategoryBgMaskConfig] = {
        "candle": CategoryBgMaskConfig(threshold=0.5),
        "cashew": CategoryBgMaskConfig(threshold=0.5),
        "chewinggum": CategoryBgMaskConfig(threshold=0.5),
        "fryum": CategoryBgMaskConfig(threshold=0.6),
        "macaroni1": CategoryBgMaskConfig(threshold=0.5),
        "macaroni2": CategoryBgMaskConfig(threshold=0.7),
        "pcb1": CategoryBgMaskConfig(
            threshold=0.3,
            sample_positive_points=True,
            positive_center_side=(196, 384),
            num_positive_points=30,
            fill_holes=True,
        ),
        "pcb2": CategoryBgMaskConfig(threshold=0.3),
        "pcb3": CategoryBgMaskConfig(
            threshold=0.5,
            sample_positive_points=True,
            positive_center_side=(128, 384),
            num_positive_points=30,
            fill_holes=True,
        ),
        "pcb4": CategoryBgMaskConfig(threshold=0.5),
        "pipe_fryum": CategoryBgMaskConfig(threshold=0.75),
    }
    pcb1_bottom_indices: set[int] = set(
        list(range(51, 83)) + list(range(100, 182)) + [185] + list(range(187, 201))
    )

    def __init__(self):
        super().__init__(VisA())

    def postprocess_sam_mask(
        self,
        *,
        category: str,
        index: int,
        sam_mask: Bool[Tensor, "H W"],
        pca_mask: Bool[Tensor, "H W"],
    ) -> Bool[Tensor, "H W"]:
        if category != "pcb1":
            return sam_mask
        mask_np = sam_mask.cpu().numpy().astype(np.uint8)
        if mask_np.sum() == 0:
            return sam_mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        main_mask = cv2.morphologyEx(mask_np * 255, cv2.MORPH_OPEN, kernel)
        if main_mask.sum() == 0:
            main_mask = mask_np * 255
        contours, _ = cv2.findContours(
            main_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return sam_mask
        main_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_contour)
        mask_np[y : y + h, x : x + w] = 1
        if w <= 0 or h <= 0:
            return sam_mask
        add_w = max(1, w * 3 // 10)
        add_h = max(1, h * 2 // 5)
        overlap = max(1, min(5, h // 20))
        cx = x + w // 2
        x0 = max(0, min(mask_np.shape[1] - 1, cx - add_w // 2))
        x1 = min(mask_np.shape[1], x0 + add_w)
        if index in self.pcb1_bottom_indices:
            y0 = min(mask_np.shape[0], y + h - overlap)
            y1 = min(mask_np.shape[0], y0 + add_h)
        else:
            y1 = max(0, y + overlap)
            y0 = max(0, y1 - add_h)
        if x0 < x1 and y0 < y1:
            mask_np[y0:y1, x0:x1] = 1
        return torch.from_numpy(mask_np.astype(bool))


if __name__ == "__main__":
    repro.init(42)
    dataset = VisAWithBgMask()
    for category in dataset.get_categories():
        # for category in ["pcb1"]:
        # for category in [ "pcb3"]:
        print(f"Processing category: {category}")
        # pass
        # for category in ["screw"]:
        # for category in dataset.get_categories():
        # for category in ["macaroni2", "pcb1", "pcb2", "pipe_fryum"]:
        # for category in ["macaroni2"]:
        # dataset.cache_bg_masks(
        #     category,
        #     resize=512,
        # )
        # dataset.generate_pca_rgb_views(category, resize=512)
        dataset.generate_pca_rgb_views(category, resize=518, use_clip=True)
    dataset = MVTecADWithBgMask()
    for category in dataset.get_categories():
        # for category in ["cable"]:
        # for category in ["screw"]:
        pass
        # for category in dataset.category_configs:
        print(f"Processing category: {category}")
        # dataset.cache_bg_masks(
        #     category,
        #     resize=512,
        # )
        # dataset.generate_pca_rgb_views(category, resize=512)
        dataset.generate_pca_rgb_views(category, resize=518, use_clip=True)
    # for category in dataset.get_categories():
    #     dataset.generate_pca_views(
    #         category,
    #         resize=512,
    #         center_crop=ImageSize.fromhw((512, 512)),
    #     )
