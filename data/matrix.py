import numpy as np
import cv2
from jaxtyping import UInt8
from numbers import Number


def combine_affine(*matrixes: np.ndarray) -> np.ndarray:
    ret = np.eye(3, dtype=np.float32)
    for mat in matrixes:
        m3 = np.vstack([mat, [0, 0, 1]]).astype(np.float32)
        ret = ret @ m3
    return ret[:2].astype(np.float32)


def get_translation_matrix(tx: float | int, ty: float | int) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty]], dtype=np.float32)


def get_matrix_before_padding(mat: np.ndarray, padding: int) -> np.ndarray:
    return combine_affine(
        get_translation_matrix(-padding, -padding),
        mat,
        get_translation_matrix(padding, padding),
    )


def get_matrix_after_padding(mat: np.ndarray, padding: int) -> np.ndarray:
    return combine_affine(
        get_translation_matrix(padding, padding),
        mat,
        get_translation_matrix(-padding, -padding),
    )
