import cv2
from transformers import SamModel, SamProcessor
from torch import Tensor, tensor
import torch
import numpy as np
from jaxtyping import Float, UInt8, Int, Bool

from common.image import to_pil_image
from common.image_size import ImageSize

# 全局SAM模型实例，避免重复加载
_SAM_MODEL = None
_SAM_PROCESSOR = None

type Contour = Int[np.ndarray, "N 1 2"]


def _get_sam_model_and_processor():
    """获取或初始化SAM模型和处理器"""
    global _SAM_MODEL, _SAM_PROCESSOR

    if _SAM_MODEL is None or _SAM_PROCESSOR is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _SAM_MODEL = SamModel.from_pretrained("facebook/sam-vit-huge").to(device)  # type: ignore
        _SAM_PROCESSOR = SamProcessor.from_pretrained("facebook/sam-vit-huge")
        _SAM_MODEL.eval()

    return _SAM_MODEL, _SAM_PROCESSOR


def get_image_product_mask(
    image: Float[Tensor, "C H W"],
    round_points: list[tuple[float, float]] = [
        (0.5, 0.5),
        (0.4, 0.4),
        (0.4, 0.6),
        (0.6, 0.4),
        (0.6, 0.6),
    ],
) -> UInt8[np.ndarray, "H W"]:
    H, W = ImageSize.fromtensor(image).hw()
    # 转换为PIL Image
    pil_image = to_pil_image(image)
    # 获取SAM模型和处理器
    model, processor = _get_sam_model_and_processor()
    each_point_as_predict = True
    # 生成网格采样点进行自动分割
    input_points = []
    for _x, _y in round_points:
        x, y = int(W * _x), int(H * _y)
        input_points.append([x, y])
    if not each_point_as_predict:
        input_points = [[input_points]]
    else:
        # each point as a predict
        input_points = [[[x] for x in input_points]]

    inputs = processor(
        pil_image,
        input_points=input_points,
        # input_boxes=input_boxes,
        return_tensors="pt",
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        outputs = model(**inputs)
    # 后处理masks list(1 3 H W), 3个候选掩码
    masks = processor.image_processor.post_process_masks(  # type: ignore
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),  # type: ignore
        inputs["reshaped_input_sizes"].cpu(),  # type: ignore
    )
    assert isinstance(masks, list) and len(masks) == 1
    masks = masks[0]
    if not each_point_as_predict:
        assert masks.shape == (1, 3, H, W), {masks.shape}
        masks = masks[0].numpy()
        mask_areas = [np.sum(m) for m in masks]
        # cv2.imwrite("results/debug_mask_0.png", (masks[0] * 255).astype(np.uint8))
        # cv2.imwrite("results/debug_mask_1.png", (masks[1] * 255).astype(np.uint8))
        # cv2.imwrite("results/debug_mask_2.png", (masks[2] * 255).astype(np.uint8))
    else:
        assert masks.shape == ((len(input_points[0])), 3, H, W), masks[0].shape
        masks = masks[:, 2].numpy()  # 选择每组的第3个mask作为结果
        mask_areas = [np.sum(m) for m in masks]
        # cv2.imwrite("results/debug_mask_0.png", (masks[0] * 255).astype(np.uint8))
        # cv2.imwrite("results/debug_mask_1.png", (masks[1] * 255).astype(np.uint8))
        # cv2.imwrite("results/debug_mask_2.png", (masks[2] * 255).astype(np.uint8))
    largest_mask = masks[np.argmax(mask_areas)]
    # 将 bool 掩码转换为 uint8 (0 或 255) 以便 OpenCV 使用
    mask = (largest_mask * 255).astype(np.uint8)
    return mask


def get_image_product_mask_by_box(
    image: Float[Tensor, "C H W"],
    box: tuple[int, int, int, int],
    *,
    input_points: list[tuple[int, int]] | None = None,
    input_labels: list[int] | None = None,
    pca_mask: Bool[Tensor, "H W"] | None = None,
    check_pca_overlap: bool = False,
    check_pca_coverage: bool = False,
    log_prefix: str = "",
) -> Bool[Tensor, "H W"]:
    H, W = ImageSize.fromtensor(image).hw()
    pil_image = to_pil_image(image)
    model, processor = _get_sam_model_and_processor()
    input_boxes = [[list(map(int, box))]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor_kwargs = {
        "input_boxes": input_boxes,
        "return_tensors": "pt",
    }
    if input_points:
        processor_kwargs["input_points"] = [[list(map(int, p)) for p in input_points]]
        if input_labels is None:
            input_labels = [1] * len(input_points)
        processor_kwargs["input_labels"] = [[int(x) for x in input_labels]]
    inputs = processor(pil_image, **processor_kwargs).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    masks = processor.image_processor.post_process_masks(  # type: ignore
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),  # type: ignore
        inputs["reshaped_input_sizes"].cpu(),  # type: ignore
    )
    assert isinstance(masks, list) and len(masks) == 1
    masks = masks[0]
    assert masks.shape == (1, 3, H, W), masks.shape
    masks = masks[0].numpy()
    if (
        (check_pca_overlap or check_pca_coverage)
        and pca_mask is not None
        and bool(pca_mask.any())
    ):
        pca_np = pca_mask.cpu().numpy().astype(bool)
        overlap_nums = [np.logical_and(m, pca_np).sum() for m in masks]
        if check_pca_coverage:
            scores = [
                (overlap / (np.sum(m) + 1e-6)) for overlap, m in zip(overlap_nums, masks)
            ]
            metric_name = "coverage"
        else:
            scores = [(overlap / (pca_np.sum() + 1e-6)) for overlap in overlap_nums]
            metric_name = "overlap"
        best_idx = int(np.argmax(scores))
        if best_idx != 0:
            suffix = f" {log_prefix}" if log_prefix else ""
            print(
                f"[SAM] candidate {best_idx} selected by PCA {metric_name} (best={scores[best_idx]:.4f}).{suffix}"
            )
        chosen_mask = masks[best_idx]
    else:
        mask_areas = [np.sum(m) for m in masks]
        chosen_mask = masks[int(np.argmax(mask_areas))]
    return tensor(chosen_mask).bool()


def get_contour_by_mask(mask: UInt8[np.ndarray, "H W"]) -> Contour:
    # 查找轮廓
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,  # 只检索外部轮廓
        cv2.CHAIN_APPROX_SIMPLE,  # 压缩水平、垂直和对角线段，只保留端点
    )
    assert len(contours) > 0, "No contours found in the image."
    # 选择最大轮廓
    largest_contour = max(contours, key=cv2.contourArea)
    return largest_contour
