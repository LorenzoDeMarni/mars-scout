"""Turn a 1 m elevation model into the rover planner's cost layers.

Each planning cell (CELL_M metres a side) is judged on a PATCH_M metre patch of the DEM centred on it:
  slope   - tilt of the best-fit plane through the patch, i.e. the tilt the rover's body would sit at
  rough   - RMS height of the ground above/below that plane (bumpy ground wears the wheels)
  step    - the biggest jump between neighbouring 1 m points once the plane's tilt is taken out, i.e. ledges
            the wheels can't climb (a steady slope alone is not a step)
A cell is blocked if any DEM point in its patch is missing, it is steeper than SLOPE_LIMIT_DEG, or it has a
step higher than STEP_LIMIT_M. clearance is the distance from each cell to the nearest blocked cell.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass
class Layers:
    slope_deg: np.ndarray   # float32 (rows, cols)
    rough_m: np.ndarray     # float32
    step_m: np.ndarray      # float32
    elev_m: np.ndarray      # float32, mean elevation of the patch
    blocked: np.ndarray     # bool
    clearance_m: np.ndarray  # float32, distance to the nearest blocked cell


def patches(dem: np.ndarray, cell: int, patch: int) -> np.ndarray:
    """(rows, cols, patch, patch) view: one patch per cell, centred on the cell, overlapping its neighbours."""
    pad = (patch - cell) // 2
    padded = np.pad(dem, pad, constant_values=np.nan)
    rows, cols = dem.shape[0] // cell, dem.shape[1] // cell
    return sliding_window_view(padded, (patch, patch))[::cell, ::cell][:rows, :cols]


def fit_planes(p: np.ndarray, pixel_m: float):
    """Least-squares plane through every patch. Returns slope (deg), RMS residual (m), mean elevation (m) and
    step (m): the largest difference between neighbouring residuals, i.e. a jump the plane doesn't explain.
    The patch is a regular grid centred on 0, so the x and y terms decouple and need no matrix solve."""
    n = p.shape[-1]
    off = (np.arange(n, dtype=np.float32) - (n - 1) / 2) * pixel_m
    x = off[None, :]   # varies along columns
    y = off[:, None]   # varies along rows
    z = p.astype(np.float32)
    mean = z.mean(axis=(-1, -2))
    zc = z - mean[..., None, None]
    sxx = float((x ** 2).sum() * n)
    a = (zc * x).sum(axis=(-1, -2)) / sxx   # dz/dx
    b = (zc * y).sum(axis=(-1, -2)) / sxx   # dz/dy
    resid = zc - a[..., None, None] * x - b[..., None, None] * y
    rough = np.sqrt((resid ** 2).mean(axis=(-1, -2)))
    slope = np.degrees(np.arctan(np.hypot(a, b)))
    step = max_step(resid)
    return slope.astype(np.float32), rough.astype(np.float32), mean.astype(np.float32), step


def max_step(p: np.ndarray) -> np.ndarray:
    """Largest height difference between horizontally or vertically adjacent DEM points in each patch."""
    dx = np.abs(np.diff(p, axis=-1)).max(axis=(-1, -2))
    dy = np.abs(np.diff(p, axis=-2)).max(axis=(-1, -2))
    return np.maximum(dx, dy).astype(np.float32)


def build_layers(dem: np.ndarray, pixel_m: float, cell_m: int, patch_m: int,
                 slope_limit: float, step_limit: float, chunk_rows: int = 100) -> Layers:
    cell, patch = round(cell_m / pixel_m), round(patch_m / pixel_m)
    view = patches(dem, cell, patch)
    rows, cols = view.shape[:2]
    slope = np.empty((rows, cols), np.float32)
    rough, step, elev = np.empty_like(slope), np.empty_like(slope), np.empty_like(slope)
    for r in range(0, rows, chunk_rows):  # chunked to keep memory flat on large windows
        p = view[r:r + chunk_rows]
        slope[r:r + chunk_rows], rough[r:r + chunk_rows], elev[r:r + chunk_rows], step[r:r + chunk_rows] = \
            fit_planes(p, pixel_m)
    missing = ~np.isfinite(slope) | ~np.isfinite(step)
    blocked = missing | (slope > slope_limit) | (step > step_limit)
    for a in (slope, rough, step, elev):
        a[missing] = np.nan
    # distance (in cells) from every open cell to the nearest blocked one; 0 on blocked cells
    open_mask = (~blocked).astype(np.uint8)
    clearance = cv2.distanceTransform(open_mask, cv2.DIST_L2, 5).astype(np.float32) * cell_m
    return Layers(slope, rough, step, elev, blocked, clearance)
