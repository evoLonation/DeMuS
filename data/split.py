from dataclasses import dataclass
from pathlib import Path
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from common import repro
from common.image import Image
from common.image_tool import aggregate_images
from common.utils import h5reader, h5writer
from data.align import AlignedSample, AlignedSample_, AlignedVisA
from data.background import BgMaskSample, BgMaskSample_, VisAWithBgMask
from data.base import Dataset, DatasetInline
from data.detection_dataset import DetectionDataset, TensorSample
from data.origin import OriginDataset, OriginSampleBatch
from data.utils import ImageResize, Transform, ImageSize


@dataclass
class _BBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def h(self) -> int:
        return max(0, self.y1 - self.y0)

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


class SplitVisA(DetectionDataset):
    cache_dir = Path("data_cache/split")
    view_dir = Path("results_analysis/split_view")
    cache_base_resize: ImageResize | None = 512

    split_categories = {"candle", "macaroni1", "macaroni2"}
    default_ratio = 0.8
    ratio_step = 0.05
    max_ratio = 0.98
    min_area_ratio = 0.001

    def __init__(self):
        self._base_dataset = VisAWithBgMask()
        self._align_dataset = AlignedVisA()
        name = f"{self._base_dataset.get_name()}(split)"
        super().__init__(name=name, categories=self._base_dataset.get_categories())
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._origin_resize_cache: dict[tuple[str, str], ImageResize | None] = {}
        self._align_index_maps: dict[str, list[int] | None] = {}

    def get_data_size(self, category: str) -> int:
        base_size = self._base_dataset.get_data_size(category)
        if category in self.split_categories:
            return base_size * 4
        return base_size

    def get_labels(self, category: str) -> Dataset[bool]:
        if category not in self.split_categories:
            return self._base_dataset.get_labels(category)
        _, _, labels = self._load_cache(category)
        total = labels.shape[0] * 4
        return DatasetInline(
            total,
            lambda i, labels=labels: bool(labels[i // 4, i % 4]),
        )

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        if category not in self.split_categories:
            return self._base_dataset.get_anomaly_types(category)
        _, _, labels = self._load_cache(category)
        base_anomaly_types = self._base_dataset.get_anomaly_types(category)
        total = labels.shape[0] * 4
        return DatasetInline(
            total,
            lambda i, labels=labels, base_anomaly_types=base_anomaly_types: (
                base_anomaly_types[i // 4] if bool(labels[i // 4, i % 4]) else None
            ),
        )

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        if category not in self.split_categories:
            base_tensor = self._base_dataset.get_tensor(category, transform)
            base_len = len(base_tensor)

            def getitem_override(index: int) -> TensorSample:
                sample = base_tensor[index]
                mat = self._get_align_mat(category, index, transform)
                return sample.mixin(AlignedSample_(align_mat=mat))

            return DatasetInline(base_len, getitem_override)

        self._ensure_cache(category)
        output_resize = (
            transform.resize if transform.resize is not None else self.cache_base_resize
        )
        if output_resize is None:
            raise ValueError(
                "SplitVisA requires a fixed output size for consistent shapes; "
                "set transform.resize or cache_base_resize."
            )
        origin_resize = self._get_origin_resize(category, output_resize)
        base_tensor = self._base_dataset.get_tensor(
            category, Transform.create(resize=origin_resize)
        )
        bboxes_cache, sizes_cache, _ = self._load_cache(category)
        base_len = len(base_tensor)

        target_hw = self._resolve_target_hw(output_resize)

        def getitem_override(index: int) -> TensorSample:
            base_index = index // 4
            split_index = index % 4
            sample = base_tensor[base_index]
            image = sample.image
            mask = sample.mask

            if sample.is_mixin(BgMaskSample):
                bg_mask = sample.to(BgMaskSample).bg_mask
            else:
                bg_mask = torch.ones_like(mask)

            bbox_cache = bboxes_cache[base_index, split_index]
            Hc, Wc = sizes_cache[base_index]
            H, W = image.shape[-2:]
            scale_x = W / float(Wc)
            scale_y = H / float(Hc)
            x0 = int(round(bbox_cache[0] * scale_x))
            y0 = int(round(bbox_cache[1] * scale_y))
            x1 = int(round(bbox_cache[2] * scale_x))
            y1 = int(round(bbox_cache[3] * scale_y))
            x0, y0, x1, y1 = self._clamp_box(x0, y0, x1, y1, W, H)

            image = image[:, y0:y1, x0:x1]
            mask = mask[y0:y1, x0:x1]
            bg_mask = bg_mask[y0:y1, x0:x1]

            if target_hw is not None:
                image = self._resize_float(image, target_hw)
                mask = self._resize_mask(mask, target_hw)
                bg_mask = self._resize_mask(bg_mask, target_hw)

            image = transform.apply_image_after_resize(image, index)
            mask = transform.apply_mask_after_resize(mask, index)
            bg_mask = transform.apply_mask_after_resize(bg_mask, index)

            label = bool(mask.any().item())
            out = TensorSample(image=image, mask=mask, label=label)
            out = out.mixin(BgMaskSample_(bg_mask=bg_mask))
            out = out.mixin(
                AlignedSample_(
                    align_mat=torch.eye(2, 3, dtype=torch.float32, device=image.device)
                )
            )
            return out

        return DatasetInline(base_len * 4, getitem_override)

    # ---- cache + view -------------------------------------------------
    def cache_bboxes(self, category: str, resize: ImageResize | None = None) -> None:
        resize = self.cache_base_resize if resize is None else resize
        output_path = self._get_cache_path(category, resize)
        if output_path.exists():
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)

        tensor_data = self._base_dataset.get_tensor(
            category, Transform.create(resize=resize)
        )
        bboxes: list[np.ndarray] = []
        sizes: list[np.ndarray] = []
        labels: list[np.ndarray] = []

        for i in range(len(tensor_data)):
            sample = tensor_data[i]
            if not sample.is_mixin(BgMaskSample):
                raise ValueError("BgMaskSample missing. Ensure VisAWithBgMask is used.")
            bg_mask = sample.to(BgMaskSample).bg_mask
            boxes = self._split_mask_to_boxes(bg_mask)
            box_np = np.array([list(b) for b in boxes], dtype=np.int32)
            bboxes.append(box_np)
            sizes.append(np.array(bg_mask.shape, dtype=np.int32))
            labels.append(
                np.array(
                    [
                        bool(sample.mask[y0:y1, x0:x1].any().item())
                        for (x0, y0, x1, y1) in boxes
                    ],
                    dtype=np.bool_,
                )
            )

        with h5writer(output_path) as h5f:
            h5f.create_dataset("bboxes", data=np.stack(bboxes), chunks=True)
            h5f.create_dataset("sizes", data=np.stack(sizes), chunks=True)
            h5f.create_dataset("labels", data=np.stack(labels), chunks=True)

    def generate_split_views(
        self,
        category: str,
        resize: ImageResize | None = None,
        view_resize: int = 256,
        batch_size: int = 16,
    ) -> None:
        resize = self.cache_base_resize if resize is None else resize
        self._ensure_cache(category)
        bboxes_cache, sizes_cache, _ = self._load_cache(category)
        view_dir = self.view_dir / self.get_name() / category
        view_dir.mkdir(parents=True, exist_ok=True)

        origin_dataset = OriginDataset(self._base_dataset)
        origin_tensor = origin_dataset.get_tensor(
            category, Transform.create(resize=resize)
        )
        dataloader = TensorSample.get_dataloader(
            origin_tensor, batch_size=batch_size, shuffle=False, num_workers=4
        )
        start = 0
        for batch_i, batch in enumerate(dataloader):
            batch = batch.mixin()
            assert isinstance(batch, OriginSampleBatch)
            origin_images = batch.origin_images
            view_images: list[Image] = []
            for j in range(len(origin_images)):
                idx = start + j
                origin = Image.create(origin_images[j])
                H, W = origin.hw
                Hc, Wc = sizes_cache[idx]
                scale_x = W / float(Wc)
                scale_y = H / float(Hc)

                boxes = []
                for b in bboxes_cache[idx]:
                    x0 = int(round(b[0] * scale_x))
                    y0 = int(round(b[1] * scale_y))
                    x1 = int(round(b[2] * scale_x))
                    y1 = int(round(b[3] * scale_y))
                    x0, y0, x1, y1 = self._clamp_box(x0, y0, x1, y1, W, H)
                    boxes.append((x0, y0, x1, y1))

                view_img = origin.cv2()
                for x0, y0, x1, y1 in boxes:
                    cv2.rectangle(view_img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 2)
                view_img = Image.create(view_img, is_cv2=True).resize(view_resize)
                view_images.append(view_img)
            if view_images:
                view = aggregate_images(view_images, cols=4)
                view.save(
                    view_dir / f"{batch_i}_{start:03}_{start + len(view_images):03}.png"
                )
            start += len(origin_images)

    # ---- helpers ------------------------------------------------------
    def _get_cache_path(self, category: str, resize: ImageResize | None) -> Path:
        resize_name = str(resize) if resize is not None else "default"
        return self.cache_dir / self.get_name() / resize_name / f"{category}.h5"

    def _ensure_cache(self, category: str) -> None:
        cache_path = self._get_cache_path(category, self.cache_base_resize)
        if not cache_path.exists():
            self.cache_bboxes(category, resize=self.cache_base_resize)
        if category not in self._cache:
            self._cache[category] = self._load_cache_from_file(cache_path)

    def _load_cache(self, category: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_cache(category)
        return self._cache[category]

    def _load_cache_from_file(
        self, cache_path: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with h5reader(cache_path) as h5f:
            bboxes = np.array(h5f["bboxes"])
            sizes = np.array(h5f["sizes"])
            labels = np.array(h5f["labels"])
        return bboxes, sizes, labels

    def _get_align_index_map(self, category: str) -> list[int] | None:
        if category in self._align_index_maps:
            return self._align_index_maps[category]
        mapping = getattr(self._align_dataset, "_category_mappings", {}).get(category)
        if mapping is None:
            self._align_index_maps[category] = None
            return None
        base_size = self._base_dataset.get_data_size(category)
        index_map = [-1] * base_size
        for pos, base_idx in enumerate(mapping.indices.tolist()):
            index_map[int(base_idx)] = pos
        self._align_index_maps[category] = index_map
        return index_map

    def _get_align_mat(self, category: str, index: int, transform: Transform) -> Tensor:
        mapping = getattr(self._align_dataset, "_category_mappings", {}).get(category)
        if mapping is None or (not mapping.aligned) or mapping.already_aligned:
            return torch.eye(2, 3, dtype=torch.float32)

        index_map = self._get_align_index_map(category)
        if index_map is None:
            return torch.eye(2, 3, dtype=torch.float32)
        aligned_idx = index_map[index]
        if aligned_idx < 0:
            return torch.eye(2, 3, dtype=torch.float32)

        if hasattr(self._align_dataset, "cache_base_resize"):
            cache_resize = self._align_dataset.cache_base_resize
        else:
            cache_resize = transform.resize
        align_path = self._align_dataset.get_align_mat_h5_path(category, cache_resize)
        if not align_path.exists():
            return torch.eye(2, 3, dtype=torch.float32)

        base_size = self._base_dataset.get_image_size(
            category, Transform.create(transform.resize)
        )
        cache_size = self._base_dataset.get_image_size(
            category, Transform.create(cache_resize)
        )
        with h5reader(align_path) as h5f:
            mat = torch.from_numpy(h5f["mats"][aligned_idx])  # type: ignore
            if cache_size != base_size:
                mat = self._align_dataset._scale_align_mat(
                    mat,
                    src_hw=cache_size.hw(),
                    dst_hw=base_size.hw(),
                )

        if transform.affine is not None:
            affine = transform.get_affine_params_for_index(index)
            mat = affine.apply_align_mat(mat, base_size.hw())

        if transform.is_created_by_factory and transform.center_crop is not None:
            crop_h, crop_w = transform.center_crop.hw()
            H, W = base_size.hw()
            top = max(0, (H - crop_h) // 2)
            left = max(0, (W - crop_w) // 2)
            if left != 0 or top != 0:
                mat3 = torch.eye(3, dtype=mat.dtype)
                mat3[:2] = mat
                crop_mat3 = torch.eye(3, dtype=mat.dtype)
                crop_mat3[0, 2] = float(left)
                crop_mat3[1, 2] = float(top)
                mat = (mat3 @ crop_mat3)[:2]
        return mat

    def _resize_key(self, resize: ImageResize | None) -> str:
        if resize is None:
            return "none"
        if isinstance(resize, int):
            return f"int:{resize}"
        return f"size:{resize.w}x{resize.h}"

    def _get_origin_resize(
        self, category: str, target_resize: ImageResize | None
    ) -> ImageResize | None:
        if target_resize is None:
            return None
        key = (category, self._resize_key(target_resize))
        if key in self._origin_resize_cache:
            return self._origin_resize_cache[key]

        bboxes_cache, sizes_cache, _ = self._load_cache(category)
        bbox_wh = bboxes_cache[:, :, 2:4] - bboxes_cache[:, :, 0:2]
        bbox_side = np.maximum(bbox_wh[:, :, 0], bbox_wh[:, :, 1]).astype(np.float32)
        min_hw = np.minimum(sizes_cache[:, 0], sizes_cache[:, 1]).astype(np.float32)
        min_hw = min_hw.reshape(-1, 1)
        ratios = bbox_side / np.maximum(min_hw, 1.0)
        min_ratio = float(np.min(ratios))
        min_ratio = max(min_ratio, 1e-3)

        if isinstance(target_resize, int):
            target_short = target_resize
        else:
            target_short = min(target_resize.hw())

        origin_resize = int(math.ceil(target_short / min_ratio))
        origin_resize = max(origin_resize, target_short)
        self._origin_resize_cache[key] = origin_resize
        return origin_resize

    def _resolve_target_hw(self, resize: ImageResize | None) -> tuple[int, int] | None:
        if resize is None:
            return None
        if isinstance(resize, int):
            return (resize, resize)
        return resize.hw()

    def _resize_float(self, image: Tensor, size_hw: tuple[int, int]) -> Tensor:
        if ImageSize.fromtensor(image).hw() == size_hw:
            return image
        image_b = image.unsqueeze(0)
        out = F.interpolate(
            image_b, size=size_hw, mode="bilinear", align_corners=False
        ).squeeze(0)
        return out

    def _resize_mask(self, mask: Tensor, size_hw: tuple[int, int]) -> Tensor:
        if ImageSize.fromtensor(mask).hw() == size_hw:
            return mask
        mask_b = mask.float().unsqueeze(0).unsqueeze(0)
        out = F.interpolate(mask_b, size=size_hw, mode="nearest").squeeze(0).squeeze(0)
        return out > 0.5

    def _split_mask_to_boxes(self, bg_mask: Tensor) -> list[tuple[int, int, int, int]]:
        mask_np = bg_mask.cpu().numpy().astype(np.uint8)
        H, W = mask_np.shape
        if mask_np.sum() == 0:
            return self._quadrant_boxes(mask_np)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask_np, connectivity=8
        )
        min_area = max(1, int(self.min_area_ratio * H * W))
        comps: list[tuple[int, int, int, int, int, float, float]] = []
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            cx, cy = centroids[i]
            comps.append((i, int(x), int(y), int(w), int(h), float(cx), float(cy)))

        if len(comps) < 4:
            return self._quadrant_boxes(mask_np)

        comps = sorted(comps, key=lambda c: stats[c[0]][4], reverse=True)[:4]
        selected_ids = {c[0] for c in comps}
        if len(selected_ids) != (num_labels - 1):
            labels = np.where(np.isin(labels, list(selected_ids)), labels, 0)
        boxes_with_center = []
        for comp_id, x, y, w, h, cx, cy in comps:
            bbox = _BBox(x, y, x + w, y + h)
            square = self._square_box_with_ratio(
                bbox, image_hw=(H, W), labels=labels, comp_id=comp_id
            )
            boxes_with_center.append((square, cx, cy))

        boxes_with_center = self._sort_boxes(boxes_with_center)
        return [b.to_tuple() for (b, _cx, _cy) in boxes_with_center]

    def _quadrant_boxes(self, mask_np: np.ndarray) -> list[tuple[int, int, int, int]]:
        H, W = mask_np.shape
        mid_y = H // 2
        mid_x = W // 2
        quads = [
            (0, 0, mid_x, mid_y),
            (mid_x, 0, W, mid_y),
            (0, mid_y, mid_x, H),
            (mid_x, mid_y, W, H),
        ]
        boxes = []
        for x0, y0, x1, y1 in quads:
            region = mask_np[y0:y1, x0:x1]
            if region.sum() > 0:
                ys, xs = np.where(region > 0)
                bx0 = x0 + int(xs.min())
                by0 = y0 + int(ys.min())
                bx1 = x0 + int(xs.max()) + 1
                by1 = y0 + int(ys.max()) + 1
            else:
                bx0, by0, bx1, by1 = x0, y0, x1, y1
            bbox = _BBox(bx0, by0, bx1, by1)
            square = self._square_box_with_ratio(
                bbox, image_hw=(H, W), labels=None, comp_id=None
            )
            boxes.append((square, (bx0 + bx1) / 2.0, (by0 + by1) / 2.0))
        boxes = self._sort_boxes(boxes)
        return [b.to_tuple() for (b, _cx, _cy) in boxes]

    def _square_box_with_ratio(
        self,
        bbox: _BBox,
        *,
        image_hw: tuple[int, int],
        labels: np.ndarray | None,
        comp_id: int | None,
    ) -> _BBox:
        H, W = image_hw
        long_side = max(bbox.w, bbox.h)
        ratio = self.default_ratio
        while True:
            ratio = min(self.max_ratio, max(0.01, ratio))
            side = int(math.ceil(long_side / ratio))
            side = min(side, min(H, W))
            cx = (bbox.x0 + bbox.x1) / 2.0
            cy = (bbox.y0 + bbox.y1) / 2.0
            x0 = int(round(cx - side / 2.0))
            y0 = int(round(cy - side / 2.0))
            x0 = max(0, min(x0, W - side))
            y0 = max(0, min(y0, H - side))
            x1 = x0 + side
            y1 = y0 + side
            if labels is None or comp_id is None:
                return _BBox(x0, y0, x1, y1)
            if not self._has_other_objects(labels, comp_id, x0, y0, x1, y1):
                return _BBox(x0, y0, x1, y1)
            if ratio >= self.max_ratio:
                return _BBox(x0, y0, x1, y1)
            ratio += self.ratio_step

    def _has_other_objects(
        self,
        labels: np.ndarray,
        comp_id: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> bool:
        region = labels[y0:y1, x0:x1]
        if region.size == 0:
            return False
        return bool(np.any((region != 0) & (region != comp_id)))

    def _sort_boxes(
        self, boxes: list[tuple[_BBox, float, float]]
    ) -> list[tuple[_BBox, float, float]]:
        if len(boxes) != 4:
            return sorted(boxes, key=lambda b: (b[2], b[1]))
        boxes = sorted(boxes, key=lambda b: b[2])
        top = sorted(boxes[:2], key=lambda b: b[1])
        bottom = sorted(boxes[2:], key=lambda b: b[1])
        return top + bottom

    def _clamp_box(
        self, x0: int, y0: int, x1: int, y1: int, W: int, H: int
    ) -> tuple[int, int, int, int]:
        x0 = max(0, min(x0, W - 1))
        y0 = max(0, min(y0, H - 1))
        x1 = max(x0 + 1, min(x1, W))
        y1 = max(y0 + 1, min(y1, H))
        return x0, y0, x1, y1


if __name__ == "__main__":
    repro.init(42)
    dataset = SplitVisA()
    for cat in ["candle", "macaroni1", "macaroni2"]:
        dataset.cache_bboxes(cat, resize=512)
        dataset.generate_split_views(cat, resize=512, view_resize=128)
        dataset.generate_samples_view(cat, resize=128)
