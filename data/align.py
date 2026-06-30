from dataclasses import dataclass, field
from enum import Enum, auto
from numbers import Number
from pathlib import Path
from typing import TYPE_CHECKING, Sequence, overload, override
import numpy as np
import cv2
from torch import Tensor
from jaxtyping import Float, UInt8, Shaped, Int
import torch
from tqdm import tqdm

from common import repro
from common.algo import get_dilated_mask
from common.image_tool import add_grid_lines, aggregate_images
from common.utils import h5reader, h5writer
from data.background import (
    BgMaskDataset,
    BgMaskSample,
    BgMaskSampleBatch,
    MVTecADWithBgMask,
    VisAWithBgMask,
)
from data.base import Dataset, DatasetInline, ListDataset
from data.detection_dataset import (
    DetectionDataset,
    MetaInfo,
    MixinSampleHelper,
    TensorSample,
    TensorSampleBatch,
)
from common.image import Image
from data.matrix import (
    combine_affine,
    get_matrix_after_padding,
    get_matrix_before_padding,
    get_translation_matrix,
)
from data.utils import ImageResize, ImageSize, Transform


@dataclass
class AlignedSample_(MixinSampleHelper["AlignedSample_"]):
    align_mat: Float[Tensor, "2 3"]

    @override
    @classmethod
    def mixin_collate_fn(
        cls, mixin_batch: Sequence["AlignedSample_"], origin_batch
    ) -> "AlignedSampleBatch_":
        mats = torch.stack([x.align_mat for x in mixin_batch], dim=0)
        return AlignedSampleBatch_(align_mats=mats)


@dataclass
class AlignedSampleBatch_:
    align_mats: Float[Tensor, "B 2 3"]


if TYPE_CHECKING:

    class AlignedSample(TensorSample, AlignedSample_): ...

    class AlignedSampleBatch(TensorSampleBatch, AlignedSampleBatch_): ...

else:
    AlignedSample = AlignedSample_
    AlignedSampleBatch = AlignedSampleBatch_


class AlignType(Enum):
    ALIGNED = auto()
    CIRCLE = auto()
    UNALIGNED = auto()


@dataclass
class CategoryAlignConfig:
    aligned: bool
    already_aligned: bool = False
    is_circle: bool = False
    unaligned_samples: list[int] = field(default_factory=list)
    dilated: bool = False
    check_degree: int | None = 45

    def __post_init__(self):
        if self.already_aligned or self.is_circle:
            assert self.aligned


@dataclass(frozen=True)
class CategoryMapping:
    base_category: str
    indices: Int[Tensor, "N"]
    aligned: bool
    already_aligned: bool
    motion_type: int
    align_type: AlignType
    dilated: bool
    check_degree: int | None
    dilated_kernel_size: int = 120


class AlignedDataset(DetectionDataset):
    cache_dir = Path("data_cache/align")
    view_dir = Path("results_analysis/align_view")
    debug_view_dir = Path("results_analysis/align_debug_view")
    init_mask_view_dir = Path("results_analysis/align_init_mask_view")
    cache_base_resize: ImageResize | None = 512

    category_configs: dict[str, CategoryAlignConfig]

    def __init__(self, base_dataset: BgMaskDataset):
        self._base_dataset = base_dataset
        base_name = base_dataset.get_name()
        self._category_mappings: dict[str, CategoryMapping] = {}
        for base_category in base_dataset.get_categories():
            config = self.category_configs[base_category]
            aligned_indices = [
                i
                for i in range(base_dataset.get_data_size(base_category))
                if i not in config.unaligned_samples
            ]
            aligned_indices = torch.tensor(aligned_indices, dtype=torch.int)
            self._category_mappings[base_category] = CategoryMapping(
                base_category=base_category,
                indices=aligned_indices,
                aligned=config.aligned,
                already_aligned=config.already_aligned,
                motion_type=(
                    cv2.MOTION_TRANSLATION if config.is_circle else cv2.MOTION_EUCLIDEAN
                ),
                dilated=config.dilated,
                align_type=(
                    AlignType.UNALIGNED
                    if not config.aligned
                    else AlignType.CIRCLE if config.is_circle else AlignType.ALIGNED
                ),
                check_degree=config.check_degree,
            )
            if len(config.unaligned_samples) > 0:
                unaligned_indices = torch.tensor(
                    config.unaligned_samples, dtype=torch.int
                )
                self._category_mappings[base_category + "_unaligned"] = CategoryMapping(
                    base_category=base_category,
                    indices=unaligned_indices,
                    aligned=False,
                    already_aligned=False,
                    motion_type=cv2.MOTION_EUCLIDEAN,
                    align_type=AlignType.UNALIGNED,
                    dilated=False,
                    check_degree=None,
                )
        super().__init__(
            f"{base_name}(aligned)",
            categories=list(self._category_mappings.keys()),
        )

    def get_init_transform(
        self,
        category: str,
        index: int,
        mask: Image,
        ref_mask: Image,
    ) -> list[np.ndarray]:
        return [np.eye(2, 3, dtype=np.float32)]

    def get_category_type(self, category: str) -> AlignType:
        return self._category_mappings[category].align_type

    def get_type_categories(self, *type: AlignType) -> list[str]:
        if not type:
            return super().get_categories()
        return [
            category
            for category, mapping in self._category_mappings.items()
            if mapping.align_type == type
            or (isinstance(type, Sequence) and mapping.align_type in type)
        ]

    @staticmethod
    def _rotation_180_matrix(hw: tuple[int, int]) -> np.ndarray:
        H, W = hw
        center = (W / 2.0, H / 2.0)
        return cv2.getRotationMatrix2D(center, 180.0, 1.0).astype(np.float32)

    @staticmethod
    def _rotation_angle_deg(mat: np.ndarray) -> float:
        angle = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        return angle

    @staticmethod
    def _scale_align_mat(
        mat: torch.Tensor, src_hw: tuple[int, int], dst_hw: tuple[int, int]
    ) -> torch.Tensor:
        if src_hw == dst_hw:
            return mat
        src_h, src_w = src_hw
        dst_h, dst_w = dst_hw
        sx = dst_w / src_w
        sy = dst_h / src_h
        mat3 = torch.eye(3, dtype=mat.dtype, device=mat.device)
        mat3[:2] = mat
        scale = torch.tensor(
            [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]],
            dtype=mat.dtype,
            device=mat.device,
        )
        inv_scale = torch.tensor(
            [[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]],
            dtype=mat.dtype,
            device=mat.device,
        )
        mat3 = scale @ mat3 @ inv_scale
        return mat3[:2]

    def get_align_mat_h5_path(self, category: str, resize: ImageResize | None) -> Path:
        return (
            self.cache_dir
            / self.get_name()
            / (str(resize) if resize is not None else "default")
            / f"{category}.h5"
        )

    @override
    def get_data_size(self, category: str) -> int:
        mapping = self._category_mappings[category]
        return int(mapping.indices.numel())

    @override
    def get_labels(self, category: str) -> Dataset[bool]:
        mapping = self._category_mappings[category]
        base_labels = self._base_dataset.get_labels(mapping.base_category)
        indices = mapping.indices
        return DatasetInline(len(indices), lambda i: base_labels[int(indices[i])])

    @override
    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        mapping = self._category_mappings[category]
        base_anomaly_types = self._base_dataset.get_anomaly_types(mapping.base_category)
        indices = mapping.indices
        return DatasetInline(
            len(indices), lambda i: base_anomaly_types[int(indices[i])]
        )

    @override
    def get_tensor(self, category: str, transform: Transform):
        mapping = self._category_mappings[category]
        base_tensor = self._base_dataset.get_tensor(mapping.base_category, transform)
        assert transform.is_created_by_factory
        base_size = self._base_dataset.get_image_size(
            mapping.base_category, Transform.create(transform.resize)
        )
        if hasattr(self, "cache_base_resize"):
            cache_resize = self.cache_base_resize
        else:
            cache_resize = transform.resize
        cache_size = self._base_dataset.get_image_size(
            mapping.base_category, Transform.create(cache_resize)
        )
        crop_offset: tuple[int, int] | None = None
        if transform.center_crop is not None:
            crop_h, crop_w = transform.center_crop.hw()
            H, W = base_size.hw()
            top = max(0, (H - crop_h) // 2)
            left = max(0, (W - crop_w) // 2)
            crop_offset = (left, top)

        def get_item(idx: int):
            base_idx = int(mapping.indices[idx])
            sample = base_tensor[base_idx]
            # use_align_mat = mapping.aligned and (not mapping.already_aligned)
            if not mapping.aligned or mapping.already_aligned:
                mat = torch.eye(2, 3, dtype=torch.float32)
            else:
                with h5reader(
                    self.get_align_mat_h5_path(category, cache_resize)
                ) as h5f:
                    mat = h5f["mats"][idx]  # type: ignore
                    mat = torch.from_numpy(mat)
                    if cache_size != base_size:
                        mat = self._scale_align_mat(
                            mat,
                            src_hw=cache_size.hw(),
                            dst_hw=base_size.hw(),
                        )
            if transform.affine is not None:
                affine = transform.get_affine_params_for_index(base_idx)
                mat = affine.apply_align_mat(mat, base_size.hw())
            if crop_offset is not None:
                left, top = crop_offset
                if left != 0 or top != 0:
                    mat3 = torch.eye(3, dtype=mat.dtype)
                    mat3[:2] = mat
                    crop_mat3 = torch.eye(3, dtype=mat.dtype)
                    crop_mat3[0, 2] = float(left)
                    crop_mat3[1, 2] = float(top)
                    mat = (mat3 @ crop_mat3)[:2]
            return sample.mixin(AlignedSample_(align_mat=mat))

        return DatasetInline(len(mapping.indices), get_item)

    def cache_align_mat(
        self,
        category: str,
        resize: ImageResize,
        batch_size: int = 16,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
    ) -> None:
        mapping = self._category_mappings[category]
        assert mapping.aligned
        if mapping.already_aligned:
            print(f"Category {category} is already aligned, skip caching.")
            return
        output_h5_path = self.get_align_mat_h5_path(category, resize)
        if output_h5_path.exists():
            print(f"Align mat for category {category} already cached, skip.")
            # return
        output_align_view_dir = self.view_dir / self.get_name() / category
        output_debug_view_dir = self.debug_view_dir / self.get_name() / category
        output_init_mask_view_dir = self.init_mask_view_dir / self.get_name() / category
        output_h5_path.parent.mkdir(parents=True, exist_ok=True)
        output_align_view_dir.mkdir(parents=True, exist_ok=True)
        output_debug_view_dir.mkdir(parents=True, exist_ok=True)
        output_init_mask_view_dir.mkdir(parents=True, exist_ok=True)
        tensor_data = self._base_dataset.get_tensor(
            mapping.base_category, transform=Transform.create(resize=resize)
        )
        (H, W) = ImageSize(tensor_data[0].image).hw()
        subset_data = DatasetInline(
            len(mapping.indices), lambda idx: tensor_data[int(mapping.indices[idx])]
        )
        dataloader = TensorSample.get_dataloader(
            subset_data,
            batch_size=batch_size,
            num_workers=4,
            shuffle=False,
        )
        mats: list[np.ndarray] = []
        ecc_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            50,
            1e-4,
        )
        ref_idx = 0
        ref_sample = tensor_data[ref_idx]
        assert ref_sample.is_mixin(BgMaskSample)
        ref_mask = Image.create(ref_sample.to(BgMaskSample).bg_mask)
        ref_mask_cv2 = ref_mask.cv2()
        if mapping.dilated:
            ref_mask_dilated = get_dilated_mask(
                ref_mask_cv2,
                padding=DILATED_KERNEL_SIZE,
                kernel_size=DILATED_KERNEL_SIZE,
            )
            ref_mask_ecc = ref_mask_dilated.astype(np.float32) / 255.0
        else:
            ref_mask_ecc = ref_mask_cv2.astype(np.float32) / 255.0

        def compute_iou(a: np.ndarray, b: np.ndarray) -> float:
            a_bool = a > 0
            b_bool = b > 0
            inter = np.logical_and(a_bool, b_bool).sum()
            union = np.logical_or(a_bool, b_bool).sum()
            if union == 0:
                return 0.0
            return float(inter) / float(union)

        for i, batch in enumerate(tqdm(dataloader)):
            batch = batch.mixin()
            assert isinstance(batch, BgMaskSampleBatch)
            images = batch.images
            bg_masks = batch.bg_masks

            aligned_views = []
            debug_views = []
            warped_init_mask_views = []
            for j, (image, bg_mask) in enumerate(zip(images, bg_masks)):
                image = Image.create(image)
                bg_mask = Image.create(bg_mask)
                local_index = i * batch_size + j
                base_index = int(mapping.indices[local_index])
                bg_mask_cv2 = bg_mask.cv2()
                if base_index == ref_idx:
                    warp_matrix = np.eye(2, 3, dtype=np.float32)
                elif bg_mask_cv2.sum() == 0 or ref_mask_cv2.sum() == 0:
                    warp_matrix = np.eye(2, 3, dtype=np.float32)
                else:
                    init_matrixes = self.get_init_transform(
                        mapping.base_category, base_index, bg_mask, ref_mask
                    )
                    if mapping.dilated:
                        bg_mask_dilated = get_dilated_mask(
                            bg_mask_cv2,
                            padding=DILATED_KERNEL_SIZE,
                            kernel_size=DILATED_KERNEL_SIZE,
                        )
                        bg_mask_ecc = bg_mask_dilated.astype(np.float32) / 255.0
                    else:
                        bg_mask_ecc = bg_mask_cv2.astype(np.float32) / 255.0
                    best_iou = -1.0
                    best_warp = np.eye(2, 3, dtype=np.float32)
                    init_warped_masks = []
                    for init_matrix in init_matrixes:
                        try:
                            if mapping.dilated:
                                ecc_init_matrix = get_matrix_after_padding(
                                    init_matrix, padding=DILATED_KERNEL_SIZE
                                )
                            else:
                                ecc_init_matrix = init_matrix
                            init_bg_mask_ecc = cv2.warpAffine(
                                bg_mask_ecc,
                                ecc_init_matrix,
                                ImageSize(bg_mask_ecc).wh(),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0,
                            )
                            init_warped_masks.append(
                                (init_bg_mask_ecc * 255.0).astype(np.uint8)
                            )
                            _, candidate = cv2.findTransformECC(
                                init_bg_mask_ecc,
                                ref_mask_ecc,
                                # ecc_init_matrix.astype(np.float32),
                                np.eye(
                                    2, 3, dtype=np.float32
                                ),  # 建议传入单位矩阵作为初始矩阵，估计矩阵先作用于源图像；若直接传入估计矩阵，会出现一些奇怪的报错 NaN
                                mapping.motion_type,
                                ecc_criteria,
                                inputMask=None,  # type: ignore
                                gaussFiltSize=1,
                            )
                            candidate = combine_affine(candidate, ecc_init_matrix)
                            if mapping.dilated:
                                candidate = get_matrix_before_padding(
                                    candidate, padding=DILATED_KERNEL_SIZE
                                )
                        except cv2.error as e:
                            print(
                                f"ECC failed for {category} idx={base_index} init_matrix=\n{init_matrix}: {e}"
                            )
                            candidate = init_matrix
                        angle_deg = self._rotation_angle_deg(candidate)
                        if mapping.check_degree is not None:
                            if abs(angle_deg) > mapping.check_degree:
                                print(
                                    f"ECC rotation angle out of range: {angle_deg:.2f} in {category} idx={base_index}, use init matrix."
                                )
                                continue
                        warped_candidate = cv2.warpAffine(
                            bg_mask_cv2,
                            candidate,
                            (W, H),
                            flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0,
                        )
                        iou = compute_iou(warped_candidate, ref_mask_cv2)
                        if iou > best_iou:
                            best_iou = iou
                            best_warp = candidate
                    warp_matrix = best_warp
                    init_warped_masks = [
                        Image.create(m, is_cv2=True) for m in init_warped_masks
                    ]
                    init_warped_masks = [
                        Image.create(
                            (
                                ref_mask.to_float().tensor
                                if not mapping.dilated
                                else torch.from_numpy(
                                    ref_mask_dilated.astype(np.float32) / 255.0  # type: ignore
                                )
                            )
                            * 0.5
                            + m.to_float().tensor * 0.5
                        ).resize(256)
                        for m in init_warped_masks
                    ]
                    warped_init_mask_views.extend(init_warped_masks)
                angle_deg = self._rotation_angle_deg(warp_matrix)
                if mapping.check_degree is not None:
                    assert (
                        abs(angle_deg) <= mapping.check_degree
                    ), f"Rotation angle out of range: {angle_deg:.2f} in {category} idx={base_index}"
                mats.append(warp_matrix)

                warped_mask_cv2 = cv2.warpAffine(
                    bg_mask_cv2,
                    warp_matrix,
                    (W, H),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                warped_bg_mask = Image.create(warped_mask_cv2, is_cv2=True)
                ref_mask_f = ref_mask.to_float().tensor / 2
                warped_mask_f = warped_bg_mask.to_float().tensor / 2
                overlay_mask = Image.create(
                    torch.stack(
                        [ref_mask_f, warped_mask_f, torch.zeros_like(ref_mask_f)],
                        dim=0,
                    )
                )
                debug_views.extend(
                    [
                        # ref_mask.resize(256),
                        # bg_mask.resize(256),
                        # warped_bg_mask.resize(256),
                        overlay_mask.resize(256),
                    ]
                )

                aligned_cv2 = cv2.warpAffine(
                    image.cv2(),
                    warp_matrix,
                    (W, H),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                aligned_image = Image.create(aligned_cv2, is_cv2=True).resize(256)
                aligned_image = add_grid_lines(aligned_image, grid=(8, 8))
                aligned_views.append(aligned_image)

            aggregate_images(aligned_views, cols=4).save(
                output_align_view_dir / f"{i}.png"
            )
            aggregate_images(debug_views, cols=4).save(
                output_debug_view_dir / f"{i}.png"
            )
            aggregate_images(warped_init_mask_views, cols=len(init_warped_masks)).save(  # type: ignore
                output_init_mask_view_dir / f"{i}.png"
            )
        mats_np = np.stack(mats, axis=0).astype(np.float32)
        with h5writer(output_h5_path) as h5f:
            h5f.create_dataset("mats", data=mats_np, chunks=True)

    def generate_align_views(
        self,
        category: str,
        resize: ImageResize,
        batch_size: int = 16,
    ) -> None:
        mapping = self._category_mappings[category]
        output_align_view_dir = self.view_dir / self.get_name() / category
        output_align_view_dir.mkdir(parents=True, exist_ok=True)

        tensor_data = self._base_dataset.get_tensor(
            mapping.base_category, transform=Transform.create(resize=resize)
        )
        (H, W) = ImageSize(tensor_data[0].image).hw()
        subset_data = DatasetInline(
            len(mapping.indices), lambda idx: tensor_data[int(mapping.indices[idx])]
        )
        dataloader = TensorSample.get_dataloader(
            subset_data,
            batch_size=batch_size,
            num_workers=4,
            shuffle=False,
        )

        mats_np: np.ndarray | None = None
        if mapping.aligned and (not mapping.already_aligned):
            h5_path = self.get_align_mat_h5_path(category, resize)
            if not h5_path.exists():
                raise FileNotFoundError(
                    f"Align mat cache not found for category={category}, resize={resize}: {h5_path}"
                )
            with h5reader(h5_path) as h5f:
                mats_np = h5f["mats"][:]  # type: ignore
            assert mats_np is not None
            assert len(mats_np) == len(mapping.indices), (
                f"Cached mats count mismatch for {category}: "
                f"{len(mats_np)} != {len(mapping.indices)}"
            )

        for i, batch in enumerate(tqdm(dataloader)):
            batch = batch.mixin()
            assert isinstance(batch, BgMaskSampleBatch)
            images = batch.images

            aligned_views = []
            for j, image in enumerate(images):
                image = Image.create(image)
                local_index = i * batch_size + j
                if mats_np is None:
                    warp_matrix = np.eye(2, 3, dtype=np.float32)
                else:
                    warp_matrix = mats_np[local_index].astype(np.float32)
                aligned_cv2 = cv2.warpAffine(
                    image.cv2(),
                    warp_matrix,
                    (W, H),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                aligned_image = Image.create(aligned_cv2, is_cv2=True).resize(256)
                # aligned_image = add_grid_lines(aligned_image, grid=(8, 8))
                aligned_views.append(aligned_image)

            aggregate_images(aligned_views, cols=4).save(
                output_align_view_dir / f"{i}.png"
            )


DILATED_KERNEL_SIZE = 120


class AlignedMVTecAD(AlignedDataset):
    category_configs: dict[str, CategoryAlignConfig] = {
        "bottle": CategoryAlignConfig(
            aligned=True, already_aligned=True, is_circle=True
        ),
        "cable": CategoryAlignConfig(aligned=True, already_aligned=True),
        "capsule": CategoryAlignConfig(aligned=True, already_aligned=True),
        "carpet": CategoryAlignConfig(aligned=False),
        "grid": CategoryAlignConfig(aligned=False),
        "hazelnut": CategoryAlignConfig(aligned=False),
        "leather": CategoryAlignConfig(aligned=False),
        "metal_nut": CategoryAlignConfig(aligned=True),
        "pill": CategoryAlignConfig(aligned=True, already_aligned=True),
        "screw": CategoryAlignConfig(aligned=True, check_degree=None, dilated=True),
        "tile": CategoryAlignConfig(aligned=False),
        "toothbrush": CategoryAlignConfig(aligned=True, already_aligned=True),
        "transistor": CategoryAlignConfig(
            aligned=True, unaligned_samples=[91, 92, 93, 94, 95, 96, 97, 98, 99]
        ),
        "wood": CategoryAlignConfig(aligned=False),
        "zipper": CategoryAlignConfig(aligned=True, already_aligned=True),
    }

    def __init__(self):
        self._screw_ref_info: tuple[tuple[float, float], float] | None = None
        super().__init__(MVTecADWithBgMask())

    def get_init_transform(
        self, category: str, index: int, mask: Image, ref_mask: Image
    ) -> list[np.ndarray]:
        if category == "screw":
            mask_cv2 = mask.cv2()
            ref_mask_cv2 = ref_mask.cv2()
            if mask_cv2.sum() == 0 or ref_mask_cv2.sum() == 0:
                return [np.eye(2, 3, dtype=np.float32)]

            def get_min_area_rect(
                mask_cv2: UInt8[np.ndarray, "H W"],
            ) -> tuple[tuple[float, float], float, UInt8[np.ndarray, "H W"]] | None:
                contours, _ = cv2.findContours(
                    mask_cv2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if not contours:
                    return None
                contour = max(contours, key=cv2.contourArea)
                # 4.5版本定义为，x轴顺时针旋转最先重合的边为w，angle为x轴顺时针旋转的角度，angle取值为(0,90]
                # https://zhuanlan.zhihu.com/p/491547614
                (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
                rect_pts = cv2.boxPoints(((cx, cy), (w, h), angle))
                rect = np.zeros(mask_cv2.shape, dtype=np.uint8)
                rect = cv2.drawContours(
                    rect, [rect_pts.astype(int)], 0, 255, thickness=-1
                )
                # 调整angle使得w为较长边，angle取值为(-90,90]
                if w < h:
                    angle -= 90
                # 顺时针改成逆时针
                angle = -angle
                return ((cx, cy), angle, rect)

            if self._screw_ref_info is None:
                ref_mask_cv2 = get_dilated_mask(
                    ref_mask_cv2,
                    padding=DILATED_KERNEL_SIZE,
                    kernel_size=DILATED_KERNEL_SIZE,
                )
                ref_info = get_min_area_rect(ref_mask_cv2)
                if ref_info is None:
                    return [np.eye(2, 3, dtype=np.float32)]
                Image.create(
                    (ref_info[2] * 0.5 + ref_mask_cv2 * 0.5).astype(np.uint8),
                    is_cv2=True,
                ).save(f"results_analysis/align_debug_view/screw_min_rect/0_ref.png")
                self._screw_ref_info = ref_info[0:2]
            (ref_cx, ref_cy), ref_angle = self._screw_ref_info
            mask_cv2 = get_dilated_mask(
                mask_cv2,
                padding=DILATED_KERNEL_SIZE,
                kernel_size=DILATED_KERNEL_SIZE,
            )
            cur_info = get_min_area_rect(mask_cv2)
            if cur_info is None:
                return [np.eye(2, 3, dtype=np.float32)]
            (cur_cx, cur_cy), cur_angle, cur_rect = cur_info
            delta_angle = ref_angle - cur_angle
            rotate_angles = [
                delta_angle,
                delta_angle + 180,
            ]
            rotate_matrixes = [
                cv2.getRotationMatrix2D((cur_cx, cur_cy), angle, 1.0)
                for angle in rotate_angles
            ]
            tx = ref_cx - cur_cx
            ty = ref_cy - cur_cy
            translation = get_translation_matrix(tx, ty)
            matrixes = [
                combine_affine(translation, rot_matrix)
                for rot_matrix in rotate_matrixes
            ]
            Image.create(
                (cur_rect * 0.5 + mask_cv2 * 0.5).astype(np.uint8), is_cv2=True
            ).save(f"results_analysis/align_debug_view/screw_min_rect/{index}.png")
            wraped_rect = cv2.warpAffine(
                cur_rect,
                matrixes[0],
                ImageSize(mask_cv2).wh(),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            Image.create(wraped_rect, is_cv2=True).save(
                f"results_analysis/align_debug_view/screw_warped_min_rect/{index}.png"
            )
            wraped_mask = cv2.warpAffine(
                mask_cv2,
                matrixes[0],
                ImageSize(mask_cv2).wh(),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            Image.create(wraped_mask, is_cv2=True).save(
                f"results_analysis/align_debug_view/screw_warped_mask/{index}.png"
            )
            matrixes = [
                get_matrix_before_padding(mat, padding=DILATED_KERNEL_SIZE)
                for mat in matrixes
            ]
            return matrixes
        elif category == "metal_nut":
            init_matrices = []
            (H, W) = mask.hw
            (cx, cy) = (W / 2.0, H / 2.0)
            for degree in [0, 15, 30, 330, 345]:
                rotation_matrix = cv2.getRotationMatrix2D((cx, cy), degree, 1.0)
                init_matrices.append(rotation_matrix)
            return init_matrices
        return super().get_init_transform(category, index, mask, ref_mask)


class AlignedVisA(AlignedDataset):
    category_configs: dict[str, CategoryAlignConfig] = {
        "candle": CategoryAlignConfig(aligned=True, already_aligned=True),
        "capsules": CategoryAlignConfig(aligned=False),
        "cashew": CategoryAlignConfig(
            aligned=True, unaligned_samples=[144, 145, 146, 147, 148, 149]
        ),
        "chewinggum": CategoryAlignConfig(aligned=True),
        "fryum": CategoryAlignConfig(
            aligned=True, is_circle=True, unaligned_samples=[94, 100, 103, 108, 109]
        ),
        "macaroni1": CategoryAlignConfig(aligned=False),
        "macaroni2": CategoryAlignConfig(aligned=False),
        "pcb1": CategoryAlignConfig(aligned=True),
        "pcb2": CategoryAlignConfig(aligned=True),
        "pcb3": CategoryAlignConfig(aligned=True),
        "pcb4": CategoryAlignConfig(aligned=True),
        "pipe_fryum": CategoryAlignConfig(
            aligned=True, unaligned_samples=list(range(140, 150))
        ),
    }

    def __init__(self):
        super().__init__(VisAWithBgMask())

    def get_init_transform(
        self, category: str, index: int, mask: Image, ref_mask: Image
    ) -> list[np.ndarray]:
        hw = mask.hw
        category_reverse_indices = {
            "pcb1": set(VisAWithBgMask.pcb1_bottom_indices),
            "pcb2": set([118, 140, 141, 146, 147]),
            "pcb3": set([144, 154, 155, 200]),
        }
        if (
            category in category_reverse_indices
            and index in category_reverse_indices[category]
        ):
            return [self._rotation_180_matrix(hw)]
        return super().get_init_transform(category, index, mask, ref_mask)


if __name__ == "__main__":
    repro.init(42)
    # dataset = MVTecADWithBgMask()
    # visa = AlignedVisA()
    # for category in visa.get_type_categories(AlignType.ALIGNED, AlignType.CIRCLE):
    # for category in ["pcb2"]:
    #     print(f"Caching align mat for category: {category}")
    #     visa.cache_align_mat(category, resize=512)

    mvtec = AlignedMVTecAD()
    # for category in mvtec.get_type_categories(AlignType.ALIGNED, AlignType.CIRCLE):
    for category in ["screw"]:
        # for category in ["metal_nut"]:
        print(f"Caching align mat for category: {category}")
        mvtec.cache_align_mat(category, resize=512)
