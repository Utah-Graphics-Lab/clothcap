import os
import cv2 as cv
import numpy as np


def visualize_markers(
    img: np.ndarray,
    markers: np.ndarray,
    marker_colors=(
        (69, 189, 105),  # green left
        (164, 83, 57),  # blue right
        (20, 235, 246),  # yellow up
        (36, 32, 237),  # red down
    ),
    line_width: int = 1,
):
    markers = markers.reshape(-1, 5, 2)
    for marker in markers:
        for j in range(1, 5):
            cv.line(
                img,
                marker[0].astype(int),
                marker[j].astype(int),
                marker_colors[j - 1],
                line_width,
            )
        cv.circle(
            img,
            marker[0].astype(int),
            1,
            [255, 255, 255],
            -1,
        )
    return img


def visualize_recognition(
    img: np.ndarray,
    markers: np.ndarray,
    labels: np.ndarray,
    color: tuple = (0, 255, 0),
):
    assert len(labels) == len(markers)
    for j, marker in enumerate(markers):
        cv.putText(
            img,
            str(labels[j]),
            (int(marker[0][0]), int(marker[0][1])),
            cv.FONT_HERSHEY_SIMPLEX,
            0.3,
            color,
            1,
        )
    return img


def visualize_uv(
    crops,
    outputs,
    crop_ids,
    stem: str,
    output_dir: str,
    threshold: float = 0.5,
    gap: int = 6,
    n_cols: int = 8,
    n_rows: int = 8,
    tile_size: int = 256,
):
    os.makedirs(output_dir, exist_ok=True)
    n_crops = len(crops)
    if n_crops == 0:
        return

    # crops: tensor (N, C, H, W) float [0,1] or uint8
    crops_np = crops.numpy() if hasattr(crops, "numpy") else crops
    if crops_np.dtype != np.uint8:
        crops_np = (crops_np * 255).clip(0, 255).astype(np.uint8)
    # CHW → HWC BGR
    crops_np = crops_np.transpose(0, 2, 3, 1)[..., ::-1]

    src_h, src_w = crops_np.shape[1], crops_np.shape[2]
    scale_x = tile_size / src_w
    scale_y = tile_size / src_h

    per_page = n_cols * n_rows
    n_pages = (n_crops + per_page - 1) // per_page

    canvas_h = n_rows * (tile_size + gap) + gap
    canvas_w = n_cols * (tile_size + gap) + gap

    for page in range(n_pages):
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        start = page * per_page
        end = min(start + per_page, n_crops)

        for slot, j in enumerate(range(start, end)):
            row, col = divmod(slot, n_cols)
            y0 = gap + row * (tile_size + gap)
            x0 = gap + col * (tile_size + gap)

            tile = cv.resize(crops_np[j], (tile_size, tile_size), interpolation=cv.INTER_LINEAR)
            canvas[y0:y0 + tile_size, x0:x0 + tile_size] = tile

            # UV points as small outlined circles
            for p, x, y in outputs[j].reshape(-1, 3):
                if p < threshold:
                    continue
                cx = np.clip(int(round(x * scale_x)) + x0, x0, x0 + tile_size - 1)
                cy = np.clip(int(round(y * scale_y)) + y0, y0, y0 + tile_size - 1)
                canvas[cy, cx] = (255, 255, 255)

            # label
            cv.putText(
                canvas,
                str(crop_ids[j]),
                (x0 + 3, y0 + 12),
                cv.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1,
                cv.LINE_AA,
            )

        cv.imwrite(os.path.join(output_dir, f"{stem}_{page}.png"), canvas)


def visualize_recovered_2d(
    img: np.ndarray,
    recovered_coord2D: np.ndarray,
):
    for vert in recovered_coord2D:
        cv.circle(
            img,
            vert.astype(int),
            1,
            [255, 0, 0],
            -1,
        )
    return img
