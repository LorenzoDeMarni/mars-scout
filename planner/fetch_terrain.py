"""Download a 4 x 4 km window of NASA's 1 m HiRISE elevation model around Curiosity's recent drive.

Usage: uv run python planner/fetch_terrain.py
Reads data/curiosity/MSL_waypoints.json (written by planner/fetch_curiosity.py).
Writes data/planner/dem_1m.npy (elevation in metres, NaN where the mosaic has no data) and
data/planner/dem_1m.json (its bounds). Only the window is read, over HTTP; the full file is 3.9 GB.
Source: MSL Gale DEM Mosaic 1 m v3, from HiRISE stereo pairs (USGS Astrogeology Science Center).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.env import Env
from rasterio.windows import Window, from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rover import AREA_M, MARS_RADIUS_M, SOL_FIRST, SOL_LAST  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/planner"
URL = "/vsicurl/https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/MSL/MSL_Gale_DEM_Mosaic_1m_v3.tif"
CHUNK_ROWS = 100


def drive_window():
    """Square AREA_M window (in DEM metres) centred on the drive between SOL_FIRST and SOL_LAST."""
    feats = json.loads((ROOT / "data/curiosity/MSL_waypoints.json").read_text())["features"]
    pts = [f["properties"] for f in feats if SOL_FIRST <= f["properties"]["sol"] <= SOL_LAST]
    xs = [math.radians(p["lon"]) * MARS_RADIUS_M for p in pts]
    ys = [math.radians(p["lat"]) * MARS_RADIUS_M for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = AREA_M / 2
    return cx - half, cy - half, cx + half, cy + half


def main():
    left, bottom, right, top = drive_window()
    OUT.mkdir(parents=True, exist_ok=True)
    with Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
             GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="5"):
        with rasterio.open(URL) as ds:
            window = from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
            h, w = int(window.height), int(window.width)
            print(f"reading {w} x {h} pixels at {ds.res[0]} m", flush=True)
            parts = []
            for row in range(0, h, CHUNK_ROWS):
                part = Window(window.col_off, window.row_off + row, w, min(CHUNK_ROWS, h - row))
                for attempt in range(6):  # long reads over HTTP sometimes fail part-way
                    try:
                        parts.append(ds.read(1, window=part))
                        break
                    except rasterio.errors.RasterioIOError:
                        if attempt == 5:
                            raise
                print(f"rows {row + part.height}/{h}", flush=True)
            dem = np.vstack(parts).astype(np.float32)
            dem[dem == ds.nodata] = np.nan
            b = ds.window_bounds(window)
            pixel_m = float(ds.res[0])
    np.save(OUT / "dem_1m.npy", dem)
    deg = lambda m: math.degrees(m / MARS_RADIUS_M)  # noqa: E731
    meta = {"west": deg(b[0]), "south": deg(b[1]), "east": deg(b[2]), "north": deg(b[3]),
            "pixel_m": pixel_m, "shape": list(dem.shape),
            "source": "MSL Gale DEM Mosaic 1 m v3 (HiRISE stereo), USGS Astrogeology Science Center"}
    (OUT / "dem_1m.json").write_text(json.dumps(meta, indent=1))
    valid = np.isfinite(dem)
    print(f"saved {dem.shape}, {valid.mean():.1%} valid, elevation {np.nanmin(dem):.0f} to {np.nanmax(dem):.0f} m")


if __name__ == "__main__":
    main()
