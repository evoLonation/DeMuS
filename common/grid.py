def get_grid_size(
    image_size: tuple[int, int],
    patch_size: int,
) -> tuple[int, int]:
    assert image_size[0] % patch_size == 0 and image_size[1] % patch_size == 0
    PH = image_size[0] // patch_size
    PW = image_size[1] // patch_size
    return PH, PW


def get_cropped_grid_size(
    image_size: tuple[int, int],
    patch_size: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    PH = image_size[0] // patch_size
    PW = image_size[1] // patch_size
    cropped_height = PH * patch_size
    cropped_width = PW * patch_size
    return (PH, PW), (cropped_height, cropped_width)


def get_patch_coord(
    image_size: tuple[int, int],
    patch_size: int,
    index: int,
) -> tuple[int, int]:
    PH, PW = get_grid_size(image_size, patch_size)
    row = index // PW
    col = index % PW
    return row, col
