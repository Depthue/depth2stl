"""Turn a grayscale height map into a closed, printable triangle mesh.

The mesh has a top surface with one vertex per pixel, four walls and a flat bottom.
Every edge is shared by exactly two triangles, and every triangle is wound
counter-clockwise when seen from outside, so the normals point outward.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image

PathLike = Union[str, os.PathLike]

# Pillow modes that hold 16-bit samples. "I" is what older Pillow versions use for 16-bit PNGs.
_SIXTEEN_BIT = {"I;16", "I;16B", "I;16L", "I;16N", "I"}


def load_heightmap(path: PathLike) -> np.ndarray:
    """Read a grayscale PNG or TIFF and return its heights as floats from 0 (black) to 1 (white).

    8-bit images are divided by 255 and 16-bit images by 65535, so the file's own
    precision is kept. Color images are converted to grayscale first.
    """
    with Image.open(path) as image:
        mode = image.mode
        if mode == "F":
            raise ValueError("32-bit float images are not supported. Save the depth map as an 8 or 16-bit grayscale PNG.")
        if mode in _SIXTEEN_BIT:
            data = np.asarray(image).astype(np.float64)
            return np.clip(data / 65535.0, 0.0, 1.0)
        if mode == "1":
            return np.asarray(image, dtype=np.float64)
        if mode != "L":
            image = image.convert("L")
        return np.asarray(image).astype(np.float64) / 255.0


def _gaussian_blur(height: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge padding, sigma in pixels."""
    radius = max(1, int(math.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    rows, cols = height.shape
    padded = np.pad(height, ((0, 0), (radius, radius)), mode="edge")
    height = sum(k * padded[:, i : i + cols] for i, k in enumerate(kernel))
    padded = np.pad(height, ((radius, radius), (0, 0)), mode="edge")
    return sum(k * padded[i : i + rows, :] for i, k in enumerate(kernel))


def prepare(height: np.ndarray, invert: bool = False, smooth: float = 0.0, max_side: Optional[int] = None) -> np.ndarray:
    """Optional clean-up before meshing.

    invert:   swap raised and deep (white becomes the lowest point).
    smooth:   Gaussian blur radius in pixels, 0 for none. Removes stair steps from 8-bit maps.
    max_side: shrink the map so its longer side has at most this many pixels, keeping the aspect.
    """
    height = np.asarray(height, dtype=np.float64)
    if height.ndim != 2:
        raise ValueError(f"Expected a 2D height map, got shape {height.shape}.")
    if max_side and max(height.shape) > max_side:
        scale = max_side / max(height.shape)
        size = (max(2, round(height.shape[1] * scale)), max(2, round(height.shape[0] * scale)))
        box = getattr(Image, "Resampling", Image).BOX
        height = np.asarray(Image.fromarray(height.astype(np.float32)).resize(size, box), dtype=np.float64)
    if smooth > 0:
        height = _gaussian_blur(height, smooth)
    if invert:
        height = 1.0 - height
    return np.clip(height, 0.0, 1.0)


def _perimeter(rows: int, cols: int) -> np.ndarray:
    """Grid indices of the border pixels, counter-clockwise seen from above, each corner once."""
    index = np.arange(rows * cols).reshape(rows, cols)
    bottom = index[rows - 1, :]           # left to right along the image's bottom row
    right = index[rows - 2 :: -1, cols - 1]  # up the right column
    top = index[0, cols - 2 :: -1]         # right to left along the top row
    left = index[1 : rows - 1, 0]          # down the left column
    return np.concatenate([bottom, right, top, left])


def heightmap_to_mesh(
    height: np.ndarray, width: float = 100.0, base: float = 2.0, relief: float = 3.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a watertight mesh from a height map with values from 0 to 1.

    width:  size along the image's horizontal axis, in millimetres. The other side
            follows the image's aspect: width * (rows - 1) / (cols - 1), because
            vertices sit on pixel centres.
    base:   solid thickness under the lowest point, in millimetres. Must be above 0.
    relief: height of white above black, in millimetres.

    Returns (vertices, faces): float64 (N, 3) in millimetres and int64 (M, 3) indices.
    The image reads the right way round from above: its top row is at the far edge (+Y).
    """
    height = np.asarray(height, dtype=np.float64)
    if height.ndim != 2 or min(height.shape) < 2:
        raise ValueError(f"The height map must be at least 2 by 2 pixels, got shape {height.shape}.")
    if width <= 0:
        raise ValueError("width must be above 0.")
    if base <= 0:
        raise ValueError("base must be above 0, or the walls would have no height at the lowest points.")
    if relief < 0:
        raise ValueError("relief must be 0 or more. Use invert to swap raised and deep.")

    rows, cols = height.shape
    step = width / (cols - 1)
    xs = np.arange(cols) * step
    ys = (rows - 1 - np.arange(rows)) * step
    gx, gy = np.meshgrid(xs, ys)
    top = np.column_stack([gx.ravel(), gy.ravel(), (base + relief * np.clip(height, 0.0, 1.0)).ravel()])

    ring = _perimeter(rows, cols)
    bottom = top[ring].copy()
    bottom[:, 2] = 0.0
    centre = np.array([[xs[-1] / 2, ys[0] / 2, 0.0]])
    vertices = np.vstack([top, bottom, centre])

    # Top surface: two triangles per pixel cell, counter-clockwise from above.
    index = np.arange(rows * cols).reshape(rows, cols)
    a = index[:-1, :-1].ravel()  # upper left in the image
    b = index[:-1, 1:].ravel()   # upper right
    c = index[1:, :-1].ravel()   # lower left
    d = index[1:, 1:].ravel()    # lower right
    surface = np.concatenate([np.column_stack([c, d, b]), np.column_stack([c, b, a])])

    # Walls: one quad per border edge, between the top ring and its copy at z = 0.
    n = len(ring)
    t0, t1 = ring, np.roll(ring, -1)
    b0 = rows * cols + np.arange(n)
    b1 = rows * cols + np.roll(np.arange(n), -1)
    walls = np.concatenate([np.column_stack([b0, b1, t1]), np.column_stack([b0, t1, t0])])

    # Bottom: a fan from the centre to every border edge, facing down.
    fan = np.column_stack([np.full(n, len(vertices) - 1), b1, b0])

    faces = np.concatenate([surface, walls, fan]).astype(np.int64)
    return vertices, faces
