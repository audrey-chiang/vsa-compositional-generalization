"""RAVEN's single-object panels: the attribute space, a port of RAVEN's renderer, and the datasets used here.

Attributes (RAVEN's 2x2-grid constellation, as used by Hersche et al.):
    type   0 triangle, 1 square, 2 pentagon, 3 hexagon, 4 circle
    size   0..5, small to large
    color  0..9, 0 = white fill, 9 = black fill (outlines are always black)
    pos    0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right

The drawing code is a line-for-line Python 3 port of `render_entity` and its `draw_*` helpers in the RAVEN
generator (github.com/WellyZhang/RAVEN, src/dataset/rendering.py), with the tree-node argument replaced by integer
attribute indices. Constants are quoted from src/dataset/const.py, and the four bounding boxes are the
`Distribute_Four` layout of src/dataset/build_tree.py. RAVEN draws on a black layer with value 255 - color and returns
255 - layer, which gives a white canvas, a black 2 px outline and a fill of COLOR_VALUES[color]. Rotation is a bitmap
warp with bilinear interpolation. RAVEN's canvas is 160 px; smaller images are rendered at 160 px and downsampled
with area interpolation.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np

ATTRS = ("type", "size", "color", "pos")
SIZES = {"type": 5, "size": 6, "color": 10, "pos": 4}
DIMS = tuple(SIZES[a] for a in ATTRS)                       # (5, 6, 10, 4)
TYPE_NAMES = ("triangle", "square", "pentagon", "hexagon", "circle")
POS_NAMES = ("top-left", "top-right", "bottom-left", "bottom-right")

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"

# --- const.py -----------------------------------------------------------------------------------------------------
IMAGE_SIZE = 160
DEFAULT_WIDTH = 2
TYPE_VALUES = ["none", "triangle", "square", "pentagon", "hexagon", "circle"]
SIZE_VALUES = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COLOR_VALUES = [255, 224, 196, 168, 140, 112, 84, 56, 28, 0]
ANGLE_VALUES = [-135, -90, -45, 0, 45, 90, 135, 180]

# --- build_tree.py: Distribute_Four layout, bbox = (y_centre, x_centre, height, width) -----------------------------
DISTRIBUTE_FOUR_BBOX = [
    (0.25, 0.25, 0.5, 0.5),  # top-left
    (0.25, 0.75, 0.5, 0.5),  # top-right
    (0.75, 0.25, 0.5, 0.5),  # bottom-left
    (0.75, 0.75, 0.5, 0.5),  # bottom-right
]


# --- rendering.py: draw primitives (verbatim apart from Python 3 syntax) ------------------------------------------
def _draw_polygon(img, pts, color, width):
    if color != 0:
        cv2.fillConvexPoly(img, pts, color)
        cv2.polylines(img, [pts], True, 255, width)
    else:
        cv2.polylines(img, [pts], True, 255, width)


def _draw_square(img, pt1, pt2, color, width):
    if color != 0:
        cv2.rectangle(img, pt1, pt2, color, -1)
        cv2.rectangle(img, pt1, pt2, 255, width)
    else:
        cv2.rectangle(img, pt1, pt2, 255, width)


def _draw_circle(img, center, radius, color, width):
    if color != 0:
        cv2.circle(img, center, radius, color, -1)
        cv2.circle(img, center, radius, 255, width)
    else:
        cv2.circle(img, center, radius, 255, width)


def _rotate(img, angle, center):
    M = cv2.getRotationMatrix2D(center, angle, 1)
    return cv2.warpAffine(img, M, (IMAGE_SIZE, IMAGE_SIZE), flags=cv2.INTER_LINEAR)


def render_entity(type_idx: int, size_idx: int, color_idx: int, bbox, angle_deg: float) -> np.ndarray:
    """RAVEN's render_entity with integer attribute indices. Our 0-based type index maps to
    TYPE_VALUES[type_idx + 1], skipping 'none'. Returns RAVEN's black layer."""
    entity_type = TYPE_VALUES[type_idx + 1]
    entity_size = SIZE_VALUES[size_idx]
    entity_color = COLOR_VALUES[color_idx]
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)

    center = (int(bbox[1] * IMAGE_SIZE), int(bbox[0] * IMAGE_SIZE))  # (columns, rows)
    unit = min(bbox[2], bbox[3]) * IMAGE_SIZE / 2
    color = 255 - entity_color
    width = DEFAULT_WIDTH

    if entity_type == "triangle":
        dl = int(unit * entity_size)
        pts = np.array([[center[0], center[1] - dl],
                        [center[0] + int(dl / 2.0 * np.sqrt(3)), center[1] + int(dl / 2.0)],
                        [center[0] - int(dl / 2.0 * np.sqrt(3)), center[1] + int(dl / 2.0)]],
                       np.int32).reshape((-1, 1, 2))
        _draw_polygon(img, pts, color, width)
    elif entity_type == "square":
        dl = int(unit / 2 * np.sqrt(2) * entity_size)
        _draw_square(img, (center[0] - dl, center[1] - dl), (center[0] + dl, center[1] + dl), color, width)
    elif entity_type == "pentagon":
        dl = int(unit * entity_size)
        pts = np.array([[center[0], center[1] - dl],
                        [center[0] - int(dl * np.cos(np.pi / 10)), center[1] - int(dl * np.sin(np.pi / 10))],
                        [center[0] - int(dl * np.sin(np.pi / 5)), center[1] + int(dl * np.cos(np.pi / 5))],
                        [center[0] + int(dl * np.sin(np.pi / 5)), center[1] + int(dl * np.cos(np.pi / 5))],
                        [center[0] + int(dl * np.cos(np.pi / 10)), center[1] - int(dl * np.sin(np.pi / 10))]],
                       np.int32).reshape((-1, 1, 2))
        _draw_polygon(img, pts, color, width)
    elif entity_type == "hexagon":
        dl = int(unit * entity_size)
        pts = np.array([[center[0], center[1] - dl],
                        [center[0] - int(dl / 2.0 * np.sqrt(3)), center[1] - int(dl / 2.0)],
                        [center[0] - int(dl / 2.0 * np.sqrt(3)), center[1] + int(dl / 2.0)],
                        [center[0], center[1] + dl],
                        [center[0] + int(dl / 2.0 * np.sqrt(3)), center[1] + int(dl / 2.0)],
                        [center[0] + int(dl / 2.0 * np.sqrt(3)), center[1] - int(dl / 2.0)]],
                       np.int32).reshape((-1, 1, 2))
        _draw_polygon(img, pts, color, width)
    elif entity_type == "circle":
        _draw_circle(img, center, int(unit * entity_size), color, width)
    else:
        raise ValueError(entity_type)

    return _rotate(img, angle_deg, center=center)


def render_panel(type_idx: int, size_idx: int, color_idx: int, pos_idx: int, angle_deg: float = 0.0,
                 image_size: int = IMAGE_SIZE) -> np.ndarray:
    """One single-object 2x2-grid panel as RAVEN's render_panel draws it: uint8, 255 = white background."""
    layer = render_entity(type_idx, size_idx, color_idx, DISTRIBUTE_FOUR_BBOX[pos_idx], angle_deg)
    canvas = (255 - layer).astype(np.uint8)  # render_panel: canvas - background
    if image_size != IMAGE_SIZE:
        canvas = cv2.resize(canvas, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return canvas


# --- datasets -----------------------------------------------------------------------------------------------------
def render_dataset(image_size: int = IMAGE_SIZE, n_angles: int = 8, unrotated: bool = False):
    """Every (type, size, color, pos) label, n_angles times: the k-th copy is drawn at RAVEN's angle ANGLE_VALUES[k],
    or at angle 0 for every copy if `unrotated`. Labels are in itertools.product order, copies of one label adjacent.
    Returns images uint8 (N, H, W) and labels int64 (N, 4) with columns (type, size, color, pos)."""
    images, labels = [], []
    for lab in itertools.product(*(range(k) for k in DIMS)):
        img0 = render_panel(*lab, angle_deg=0.0, image_size=image_size) if unrotated else None
        for k in range(n_angles):
            images.append(img0 if unrotated else render_panel(*lab, angle_deg=float(ANGLE_VALUES[k]), image_size=image_size))
            labels.append(lab)
    return np.stack(images).astype(np.uint8), np.asarray(labels, np.int64)


def load_dataset(image_size: int = IMAGE_SIZE, n_angles: int = 8, unrotated: bool = False):
    """render_dataset, cached in cache/ at the repository root (deleting the cache only costs re-rendering time).

    Used here: (160, 8) is the 9600-panel set of Hersche et al.'s Supplementary Note 1c, used by the Hersche
    reproduction and the type-position experiments; (160, 8, unrotated=True) is its unrotated version; (96, 4) is the
    smaller set of the four-attribute experiment."""
    path = CACHE_DIR / f"panels_{image_size}px_{n_angles}angles{'_unrotated' if unrotated else ''}.npz"
    if path.exists():
        z = np.load(path)
        return z["images"], z["labels"]
    images, labels = render_dataset(image_size, n_angles, unrotated)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=images, labels=labels)
    return images, labels
