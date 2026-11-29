"""Build the planner's terrain files from the 1 m DEM window.

Usage: uv run python planner/build_costmap.py   (after fetch_terrain.py)
Writes, for the web app (docs/data/):
  terrain.png   one pixel per planning cell. R = slope x 4 (255 = blocked), G = roughness in cm,
                B = clearance to the nearest blocked cell in m (capped at 255), A = 255
  elev.png      elevation per cell, (metres above zmin) x 10 split across R (high byte) and G (low byte)
  hazards.png   the map overlay: amber for slopes above the caution limit, red for blocked ground
  meta.json     bounds, grid size, rover limits, Curiosity's path, checks against Curiosity's own data
and raw float arrays in data/planner/ for the Node scripts.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rover import (CELL_M, MARS_RADIUS_M, PATCH_M, SLOPE_CAUTION_DEG, SLOPE_LIMIT_DEG,  # noqa: E402
                   STEP_LIMIT_M)
from terrain import build_layers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/planner"
WEB = ROOT / "docs/data"


def to_cell(meta, lat, lon):
    """(row, col) of the planning cell containing a lat/lon, or None if outside the grid."""
    deg_per_m = 180 / (math.pi * MARS_RADIUS_M)
    col = int((lon - meta["west"]) / deg_per_m // CELL_M)
    row = int((meta["north"] - lat) / deg_per_m // CELL_M)
    return (row, col) if 0 <= row < meta["rows"] and 0 <= col < meta["cols"] else None


def curiosity_in_window(meta):
    """Curiosity's end-of-drive positions inside the grid, as runs of consecutive waypoints."""
    feats = json.loads((ROOT / "data/curiosity/MSL_waypoints.json").read_text())["features"]
    runs, run = [], []
    for f in feats:
        p = f["properties"]
        if to_cell(meta, p["lat"], p["lon"]) is None:
            if run:
                runs.append(run)
                run = []
            continue
        run.append({"lat": round(p["lat"], 7), "lon": round(p["lon"], 7), "sol": p["sol"],
                    "tilt": p["tilt"], "elev": round(p["elev_geoid"], 1), "drive_m": p["dist_m"]})
    if run:
        runs.append(run)
    return runs


def drive_rate(runs):
    """Median metres driven per sol on sols Curiosity drove, inside this window."""
    per_sol = {}
    for run in runs:
        for w in run:
            per_sol[w["sol"]] = per_sol.get(w["sol"], 0) + w["drive_m"]
    driven = [m for m in per_sol.values() if m > 1]
    return float(np.median(driven)), len(driven)


def main():
    dem = np.load(SRC / "dem_1m.npy")
    dem_meta = json.loads((SRC / "dem_1m.json").read_text())
    px = dem_meta["pixel_m"]
    layers = build_layers(dem, px, CELL_M, PATCH_M, SLOPE_LIMIT_DEG, STEP_LIMIT_M)
    rows, cols = layers.slope_deg.shape
    deg_per_m = 180 / (math.pi * MARS_RADIUS_M)
    meta = {"west": dem_meta["west"], "north": dem_meta["north"],
            "east": dem_meta["west"] + cols * CELL_M * deg_per_m,
            "south": dem_meta["north"] - rows * CELL_M * deg_per_m,
            "rows": rows, "cols": cols, "cell_m": CELL_M}

    blocked = layers.blocked
    slope = np.nan_to_num(layers.slope_deg, nan=0.0)
    rough = np.nan_to_num(layers.rough_m, nan=0.0)
    elev = layers.elev_m.copy()
    zmin = float(np.nanmin(elev))
    elev = np.nan_to_num(elev, nan=zmin)

    # --- web files -----------------------------------------------------------------------------------
    WEB.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((rows, cols, 4), np.uint8)
    rgba[..., 0] = np.where(blocked, 255, np.clip(np.round(slope * 4), 0, 254))
    rgba[..., 1] = np.clip(np.round(rough * 100), 0, 255)
    rgba[..., 2] = np.clip(np.round(layers.clearance_m), 0, 255)
    rgba[..., 3] = 255
    Image.fromarray(rgba, "RGBA").save(WEB / "terrain.png", optimize=True)

    dz = np.clip(np.round((elev - zmin) * 10), 0, 65535).astype(np.uint16)
    e = np.zeros((rows, cols, 4), np.uint8)
    e[..., 0], e[..., 1], e[..., 3] = dz >> 8, dz & 255, 255
    Image.fromarray(e, "RGBA").save(WEB / "elev.png", optimize=True)

    over = np.zeros((rows, cols, 4), np.uint8)
    caution = ~blocked & (slope >= SLOPE_CAUTION_DEG)
    ramp = np.clip((slope - SLOPE_CAUTION_DEG) / (SLOPE_LIMIT_DEG - SLOPE_CAUTION_DEG), 0, 1)
    over[caution] = [245, 166, 35, 0]
    over[..., 3][caution] = (35 + 55 * ramp[caution]).astype(np.uint8)
    over[blocked] = [226, 64, 56, 120]
    Image.fromarray(over, "RGBA").save(WEB / "hazards.png", optimize=True)

    # --- checks against Curiosity's own measurements -------------------------------------------------
    runs = curiosity_in_window(meta)
    pts = [w for run in runs for w in run]
    cells = [to_cell(meta, w["lat"], w["lon"]) for w in pts]
    ours = np.array([slope[r, c] for r, c in cells])
    tilt = np.array([w["tilt"] for w in pts])
    on_blocked = int(sum(blocked[r, c] for r, c in cells))
    # waypoint positions carry a few metres of uncertainty, so also check the neighbouring cells
    near_open = int(sum(not blocked[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].all() for r, c in cells))
    rate, sols = drive_rate(runs)
    checks = {
        "waypoints": len(pts),
        "on_blocked_cells": on_blocked,
        "within_one_cell_of_open": near_open,
        "tilt_vs_slope_r": round(float(np.corrcoef(ours, tilt)[0, 1]), 2),
        "tilt_vs_slope_mae_deg": round(float(np.mean(np.abs(ours - tilt))), 1),
        "max_measured_tilt_deg": float(tilt.max()),
        "median_m_per_driving_sol": round(rate, 1),
        "driving_sols": sols,
    }

    # decoded-value spot checks, so the browser can confirm it read the PNG bytes exactly
    rng = np.random.default_rng(1)
    sample = [int(i) for i in rng.choice(rows * cols, 12, replace=False)]
    flat = rgba.reshape(-1, 4)
    meta.update({
        "zmin": zmin,
        "limits": {"slope_deg": SLOPE_LIMIT_DEG, "caution_deg": SLOPE_CAUTION_DEG, "step_m": STEP_LIMIT_M,
                   "patch_m": PATCH_M},
        "blocked_share": round(float(blocked.mean()), 3),
        "checks": checks,
        "curiosity": runs,
        "spot": [[i, *map(int, flat[i, :3])] for i in sample],
        "source": dem_meta["source"],
    })
    (WEB / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    # --- raw arrays for the Node preset/validation script ------------------------------------------------
    # rounded exactly as the browser decodes the PNGs, so Node and the app plan identical routes
    q_slope = np.where(blocked, 0, rgba[..., 0] / 4)
    q_rough = rgba[..., 1] / 100
    q_clear = rgba[..., 2].astype(np.float32)
    q_elev = zmin + dz / 10
    for name, arr in (("slope", q_slope), ("rough", q_rough), ("clearance", q_clear), ("elev", q_elev)):
        arr.astype(np.float32).tofile(SRC / f"{name}.f32")
    blocked.astype(np.uint8).tofile(SRC / "blocked.u8")

    print(f"grid {cols} x {rows} cells of {CELL_M} m, {blocked.mean():.1%} blocked")
    print(json.dumps(checks, indent=1))
    for f in ("terrain.png", "elev.png", "hazards.png", "meta.json"):
        print(f"{f}: {(WEB / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
