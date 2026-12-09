"""Single-object panels in the PoC's attribute space.

RECONSTRUCTED. The PoC's renderer (nvsa.perception.synthetic_rpm) was not available.
What is pinned by the PoC's code (smoke_test_perception.py, single_object_holdout_experiment.py):
  * one 96 x 96 grayscale image per (type, size, color, pos) label, 1200 images, values in [0, 1];
  * type order  0 circle, 1 square, 2 triangle, 3 diamond, 4 pentagon;
  * 6 sizes, 10 gray levels, positions 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
What is a CHOICE here (unknown in the PoC's code): black background, filled shape of intensity
0.25 + 0.75 * color / 9 (so color 0 is still visible), radius (0.34 + 0.10 * size) of the
quadrant half-width, no outline, no rotation.
"""

from __future__ import annotations

import itertools

import numpy as np

TYPE_NAMES = ("circle", "square", "triangle", "diamond", "pentagon")
POS_NAMES = ("top-left", "top-right", "bottom-left", "bottom-right")
N_TYPE, N_SIZE, N_COLOR, N_POS = 5, 6, 10, 4
IMAGE_SIZE = 96

# (number of vertices, rotation of first vertex) for polygon types; circle handled separately
_POLY = {1: (4, np.pi / 4), 2: (3, np.pi / 2), 3: (4, np.pi / 2), 4: (5, np.pi / 2)}


def _inside_convex(dx, dy, n, r, rot):
    ang = rot + 2 * np.pi * np.arange(n) / n
    vx, vy = r * np.cos(ang), -r * np.sin(ang)
    pos = np.ones(dx.shape, bool)
    neg = np.ones(dx.shape, bool)
    for i in range(n):
        ax, ay, bx, by = vx[i], vy[i], vx[(i + 1) % n], vy[(i + 1) % n]
        cross = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
        pos &= cross >= 0
        neg &= cross <= 0
    return pos | neg


def render(type_idx: int, size_idx: int, color_idx: int, pos_idx: int, image_size: int = IMAGE_SIZE) -> np.ndarray:
    q = image_size / 4.0
    row, col = divmod(pos_idx, 2)
    cy, cx = q + 2 * q * row, q + 2 * q * col
    r = (0.34 + 0.10 * size_idx) * q
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    if type_idx == 0:
        mask = dx * dx + dy * dy <= r * r
    else:
        n, rot = _POLY[type_idx]
        mask = _inside_convex(dx, dy, n, r, rot)
    img = np.zeros((image_size, image_size), np.float32)
    img[mask] = 0.25 + 0.75 * color_idx / (N_COLOR - 1)
    return img


def generate_dataset(image_size: int = IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """All 1200 labels, one image each, in itertools.product order (type, size, color, pos)."""
    labels = list(itertools.product(range(N_TYPE), range(N_SIZE), range(N_COLOR), range(N_POS)))
    images = np.stack([render(*l, image_size=image_size) for l in labels])
    return images, np.asarray(labels, dtype=np.int64)
