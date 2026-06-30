from typing import Sequence
import cv2
from jaxtyping import jaxtyped, Shaped
from torch import Tensor
import torch
import torch.nn.functional as F

from common.grid import get_patch_coord
from common.image import Image
from common.image_size import ImageResize


@jaxtyped(typechecker=None)
def aggregate_images(
    images: Sequence[Image | None],
    cols: int | None = None,
    rows: int | None = None,
    resize: ImageResize | None = None,
) -> Image:
    """将多张图像拼接成一张大图像"""
    if cols is None:
        assert rows is not None
        cols = (len(images) + rows - 1) // rows
    if rows is None:
        assert cols is not None
        rows = (len(images) + cols - 1) // cols
    if resize is not None:
        images = [img.resize(resize) if img is not None else None for img in images]
    first_image = next(img for img in images if img is not None)
    if len(first_image.shape) == 2:
        no_channel = True
        C = 1
        H, W = first_image.shape
    else:
        no_channel = False
        C, H, W = first_image.shape
    aggregated_image = torch.zeros((C, H * rows, W * cols), dtype=torch.uint8)
    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        if img is not None:
            img = img.to_uint8()
            aggregated_image[:, r * H : (r + 1) * H, c * W : (c + 1) * W] = (
                img.tensor if not no_channel else img.tensor.unsqueeze(0)
            )
    if no_channel:
        aggregated_image = aggregated_image.squeeze(0)
    return Image.from_tensor(aggregated_image)


def add_grid_lines(
    image: Image,
    grid: tuple[int, int] = (8, 8),
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 1,
) -> Image:
    """在图像上添加网格线"""
    cv2_img = image.cv2()
    height, width = cv2_img.shape[:2]
    grid_h, grid_w = grid
    step_y = height / grid_h
    step_x = width / grid_w
    for i in range(1, grid_h):
        y = int(round(i * step_y))
        y = min(max(y, 0), height - 1)
        cv2.line(cv2_img, (0, y), (width - 1, y), color, thickness)
    for j in range(1, grid_w):
        x = int(round(j * step_x))
        x = min(max(x, 0), width - 1)
        cv2.line(cv2_img, (x, 0), (x, height - 1), color, thickness)
    return Image.create(cv2_img, is_cv2=True)


@jaxtyped(typechecker=None)
def draw_rectangle(
    image: Image,
    index: int,
    patch_size: int,
    color: tuple[int, int, int] = (255, 0, 0),
    thickness: int = 1,
) -> Image:
    color = tuple(reversed(color))  # type: ignore # Convert RGB to BGR for OpenCV
    image_np = image.cv2()
    H, W = image_np.shape[:2]
    row, col = get_patch_coord((H, W), patch_size, index)
    top_left = (col * patch_size, row * patch_size)
    bottom_right = ((col + 1) * patch_size - 1, (row + 1) * patch_size - 1)
    cv2.rectangle(
        image_np,
        top_left,
        bottom_right,
        color,
        thickness,
    )
    return Image.from_cv2(image_np)


@jaxtyped(typechecker=None)
def draw_text(
    image: Image,
    index: int,
    patch_size: int,
    text: str,
) -> Image:
    image_np = image.cv2()
    H, W = image_np.shape[:2]
    row, col = get_patch_coord((H, W), patch_size, index)
    # 计算文本位置（patch 中心）
    center_x = col * patch_size + patch_size // 2
    center_y = row * patch_size + patch_size // 2
    # 设置字体参数
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    color = (0, 0, 255)
    thickness = 1
    # 获取文本尺寸以居中显示
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = center_x - text_size[0] // 2
    text_y = center_y + text_size[1] // 2
    cv2.putText(
        image_np,
        text,
        (text_x, text_y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return Image.from_cv2(image_np)
