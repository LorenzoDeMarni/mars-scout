"""Find rocks and steep ground in a stereo point cloud. No machine learning: geometry only.

1. Level the points with the rover's tilt sensor, so "up" is really up.
2. Estimate the ground surface: on a 25 cm grid, take the lower heights in each cell, then remove anything
   narrower than GROUND_WINDOW_M with a morphological opening. A rock is a narrow bump, so it is removed; a hill
   is wide, so it stays. The result is the ground the rock is sitting on.
3. Height above ground = point height minus that surface. Connected patches standing up more than
   ROCK_MIN_M are rocks, measured in centimetres.
4. Slope of the ground surface, per pixel, for the drivability colours.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

CELL_M = 0.25
GROUND_WINDOW_M = 2.0     # bumps narrower than this are not ground
MAX_RANGE_M = 15.0        # ground is mapped within this distance
SLOPE_RANGE_M = 12.0      # slopes are shown within this distance (stereo gets coarse further out)
ROCK_RANGE_M = 10.0       # rocks are measured within this distance
ROCK_MIN_M = 0.20         # outlined in the app (assumption)
ROCK_HAZARD_M = 0.40      # hazard: close to the height of Curiosity's 50 cm wheels (assumption)
ROCK_MAX_M = 2.5          # anything taller is a false match or an outcrop, not a rock
SLOPE_CAUTION_DEG, SLOPE_LIMIT_DEG = 15.0, 25.0  # same limits as the orbital planner

# Curiosity's body as three boxes in its own frame (x forward, y right, z down, metres, origin on the ground).
# Slightly generous: Curiosity is about 3 m long and 2.7 m wide, with 50 cm wheels and its deck about 1.1 m up.
ROVER_BOXES = np.array([
    [[-1.95, -1.45, -1.40], [1.15, 1.45, -0.45]],   # body, deck and the power source at the back
    [[-1.50, -1.45, -0.75], [1.40, 1.45, 0.10]],    # wheels and suspension
    [[0.95, -0.95, -1.20], [1.95, 0.95, -0.30]],    # robotic arm, stowed at the front
])


@dataclass
class Rock:
    outline: list           # [[x, y], ...] in image pixels
    height_m: float
    distance_m: float
    width_m: float
    north_m: float          # position relative to the rover
    east_m: float
    hazard: bool


@dataclass
class GroundCheck:
    height: np.ndarray      # height above the ground surface per pixel (m, NaN unknown)
    slope: np.ndarray       # ground slope per pixel (deg, NaN unknown)
    distance: np.ndarray    # horizontal distance from the camera per pixel (m, NaN unknown)
    rover: np.ndarray       # bool: the rover's own body
    rocks: list = field(default_factory=list)
    tilt_deg: float = float("nan")      # tilt of the ground 3-9 m away (plane fit)
    uphill: tuple = (float("nan"), float("nan"))  # (north, east) rise per metre of that plane
    coverage: float = 0.0               # share of the image that is measured ground within MAX_RANGE_M


def in_rover(points):
    """Points inside the rover's body. Parts of the rover closer than the stereo search range (1.8 m) give no
    match at all; anything that is matched and lands inside these boxes is the rover too."""
    inside = np.zeros(points.shape[:-1], bool)
    for lo, hi in ROVER_BOXES:
        inside |= np.all((points >= lo) & (points <= hi), axis=-1)
    return inside


def _fill_nearest(grid):
    """Fill NaN cells with the nearest measured cell. Returns the filled grid and the distance (cells) to data."""
    known = np.isfinite(grid)
    if not known.any():
        return grid, np.full(grid.shape, np.inf)
    dist, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    lut = np.zeros(labels.max() + 1, np.float32)
    lut[labels[known]] = grid[ys, xs]
    return lut[labels], dist


def ground_surface(north, east, up):
    """Ground height on a CELL_M grid around the camera. Returns (surface, slope_deg, origin) with origin the
    (north, east) of cell [0, 0]; cells more than 1 m from any measurement are NaN."""
    n_cells = int(2 * MAX_RANGE_M / CELL_M) + 1
    origin = np.array([-MAX_RANGE_M, -MAX_RANGE_M])
    i = np.floor((north - origin[0]) / CELL_M).astype(int)
    j = np.floor((east - origin[1]) / CELL_M).astype(int)
    ok = (i >= 0) & (i < n_cells) & (j >= 0) & (j < n_cells)
    flat = i[ok] * n_cells + j[ok]
    h = up[ok]
    # lower quartile of heights per cell: the ground, not the tops of small rocks
    order = np.lexsort((h, flat))
    flat, h = flat[order], h[order]
    starts = np.r_[0, np.nonzero(np.diff(flat))[0] + 1]
    counts = np.diff(np.r_[starts, len(flat)])
    grid = np.full(n_cells * n_cells, np.nan, np.float32)
    grid[flat[starts]] = h[starts + counts // 4]
    grid = grid.reshape(n_cells, n_cells)
    known = np.isfinite(grid)
    filled, dist = _fill_nearest(grid)
    k = int(round(GROUND_WINDOW_M / CELL_M)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)  # removes bumps narrower than the window
    ground_cells = known & (filled - opened < 0.08)             # leave the bumps (rocks) out of the ground fit
    surface, gn, ge, weight = local_plane(np.where(ground_cells, grid, 0), ground_cells, 0.75 / CELL_M)
    slope = np.degrees(np.arctan(np.hypot(gn, ge))).astype(np.float32)
    far = (dist * CELL_M > 1.0) | (weight < 0.25)
    surface[far] = np.nan
    slope[far] = np.nan
    return surface.astype(np.float32), slope, origin


def local_plane(z, mask, sigma):
    """Weighted least-squares plane around every cell (Gaussian weights, measured cells only). Unlike a plain
    average, a plane fit doesn't flatten slopes at the edge of the measured area. Returns the fitted height,
    its gradient along rows and columns (per metre) and the total weight."""
    rows, cols = np.indices(z.shape, dtype=np.float64)
    rows -= z.shape[0] / 2
    cols -= z.shape[1] / 2
    m = mask.astype(np.float64)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)  # noqa: E731
    s0 = np.maximum(blur(m), 1e-9)
    mr, mc, mz = blur(m * rows) / s0, blur(m * cols) / s0, blur(m * z) / s0
    crr = blur(m * rows * rows) / s0 - mr * mr
    ccc = blur(m * cols * cols) / s0 - mc * mc
    crc = blur(m * rows * cols) / s0 - mr * mc
    crz = blur(m * rows * z) / s0 - mr * mz
    ccz = blur(m * cols * z) / s0 - mc * mz
    det = crr * ccc - crc * crc
    det = np.where(np.abs(det) < 1e-6, np.nan, det)
    gr = (ccc * crz - crc * ccz) / det   # height change per cell, along rows (north)
    gc = (crr * ccz - crc * crz) / det   # along columns (east)
    surface = mz + gr * (rows - mr) + gc * (cols - mc)
    weight = s0 * 2 * np.pi * sigma * sigma  # roughly: how many measured cells support the fit
    return surface, gr / CELL_M, gc / CELL_M, weight / (2 * np.pi * sigma * sigma)


def _sample(grid, origin, north, east):
    """Bilinear lookup of a grid at (north, east); NaN outside."""
    gi = ((north - origin[0]) / CELL_M - 0.5).astype(np.float32)
    gj = ((east - origin[1]) / CELL_M - 0.5).astype(np.float32)
    return cv2.remap(np.nan_to_num(grid, nan=np.nan).astype(np.float32), gj, gi, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def _sits_on_ground(comp, height, distance, dist_m):
    """A real rock stands on measured ground: just below it in the image there should be ground (height near 0)
    at about the same distance."""
    ys, xs = np.nonzero(comp)
    bottom = {}
    for y, x in zip(ys, xs):
        bottom[x] = max(bottom.get(x, -1), y)
    h, w = comp.shape
    hits = total = 0
    for x, y in bottom.items():
        for dy in range(3, 12, 2):
            yy = y + dy
            if yy >= h:
                break
            total += 1
            hv, dv = height[yy, x], distance[yy, x]
            hits += bool(np.isfinite(hv) and abs(hv) < 0.12 and abs(dv - dist_m) < 1.5)
    return total > 0 and hits / total >= 0.35


def check(points_rover, points_level, cam_level, size) -> GroundCheck:
    """points_rover, points_level: (H, W, 3) 3D points in the rover and levelled frames (NaN where unknown).
    cam_level: the camera's position in the levelled frame."""
    in_box = in_rover(points_rover)
    rover = cv2.dilate(in_box.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rel = points_level - cam_level
    north, east = rel[..., 0], rel[..., 1]
    up = -points_level[..., 2]
    distance = np.hypot(north, east)
    good = np.isfinite(distance) & ~rover & (distance <= MAX_RANGE_M) & (distance >= 1.0)
    distance = np.where(good, distance, np.nan).astype(np.float32)

    result = GroundCheck(np.full((size, size), np.nan, np.float32), np.full((size, size), np.nan, np.float32),
                         distance, rover, coverage=float(good.mean()))
    if good.sum() < 500:
        return result
    surface, slope_grid, origin = ground_surface(north[good], east[good], up[good])
    n0, e0 = np.where(good, north, 0).astype(np.float32), np.where(good, east, 0).astype(np.float32)
    ground = _sample(surface, origin, n0, e0)
    height = np.where(good, up - ground, np.nan).astype(np.float32)
    slope = np.where(good & (distance <= SLOPE_RANGE_M), _sample(slope_grid, origin, n0, e0), np.nan).astype(np.float32)
    result.height, result.slope = height, slope

    # tilt of the ground 3-9 m away: least-squares plane through the measured ground there
    sel = good & (distance >= 3) & (distance <= 9) & (np.abs(height) < 0.1)
    if sel.sum() > 200:
        A = np.c_[north[sel], east[sel], np.ones(sel.sum())]
        (a, b, _), *_ = np.linalg.lstsq(A, up[sel], rcond=None)
        result.tilt_deg = float(np.degrees(np.arctan(np.hypot(a, b))))
        result.uphill = (float(a), float(b))

    # rocks: connected patches standing up from the ground, measured within ROCK_RANGE_M
    raised = (np.nan_to_num(height, nan=0) > ROCK_MIN_M / 2) & (np.nan_to_num(distance, nan=99) <= ROCK_RANGE_M)
    raised = cv2.morphologyEx(raised.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raised, connectivity=8)
    for k in range(1, n):
        comp = labels == k
        if stats[k, cv2.CC_STAT_AREA] < 25:
            continue
        hk = height[comp]
        top = float(np.percentile(hk, 90))
        if not ROCK_MIN_M <= top <= ROCK_MAX_M:
            continue
        dk = float(np.nanmedian(distance[comp]))
        if not _sits_on_ground(comp, height, distance, dk):
            continue  # nothing measured under it: a false match in the sky or on far terrain
        nk, ek = north[comp], east[comp]
        # a rock is compact: reject long thin strips (edges of ridges seen at a grazing angle)
        span = np.hypot(np.ptp(nk), np.ptp(ek))
        if span > 3.0:
            continue
        contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.5, True)[:, 0, :].tolist()
        result.rocks.append(Rock(outline, round(top, 2), round(dk, 1),
                                 round(float(span), 2), round(float(np.median(nk)), 2), round(float(np.median(ek)), 2),
                                 top >= ROCK_HAZARD_M))
    result.rocks.sort(key=lambda r: -r.height_m)
    return result
