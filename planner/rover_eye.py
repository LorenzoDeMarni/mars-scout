"""Rover's-eye views: depth, rocks and slope at Curiosity's stops, from its stereo cameras. No machine learning.

Usage: uv run python planner/rover_eye.py   (after fetch_curiosity.py and build_costmap.py)

For each stop inside the planner's map: rectify the left/right navigation-camera pair with NASA's camera models,
match them (semi-global block matching) to get a 3D point for every pixel, level the points with the rover's
tilt sensor, then find the ground, rocks and slopes (planner/ground.py). Writes, per stop, the photo and the
images for each step of the explanation, plus docs/data/eye.json with the rocks, a verdict and the checks.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ground  # noqa: E402
from rover import ATTITUDE_SIGN, MARS_RADIUS_M, SLOPE_CAUTION_DEG, SLOPE_LIMIT_DEG  # noqa: E402
from stereo import Cahvor, disparity, level, rectify  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/curiosity/stereo"
OUT = ROOT / "docs/data/eye"
SIZE = 768        # analysis resolution
PHOTO_PX = 448    # the photo shown in the app
STEP_PX = 320     # the explanation images
MIN_COVERAGE = 0.15
VERDICT_NEAR_M = 6.0


def analyse(stop, pair):
    L, R = Cahvor.parse(pair["left"]["model"]), Cahvor.parse(pair["right"]["model"])
    rect = rectify(L, R, SIZE)
    left = cv2.imread(str(SRC / pair["left"]["file"]), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(SRC / pair["right"]["file"]), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None or left.shape != (1024, 1024) or right.shape != (1024, 1024):
        return None
    lr, rr = rect.remap(left, right)
    disp = disparity(lr, rr, rect.f, rect.baseline)
    pts = rect.points(disp)
    att = (ATTITUDE_SIGN * stop["roll_deg"], ATTITUDE_SIGN * stop["pitch_deg"], stop["yaw_deg"])
    lvl = level(pts, *att)
    cam = level(rect.C_left, *att)
    g = ground.check(pts, lvl, cam, SIZE)
    rel = lvl - cam
    depth = np.hypot(rel[..., 0], rel[..., 1])  # for the depth picture: everything matched, not just near ground
    depth[g.rover] = np.nan
    return {"rect": rect, "left": lr, "right": rr, "depth": depth, "ground": g, "cam": cam}


def row_offset(left, right):
    """Median vertical mismatch (px) of features matched between the rectified images. 0 means perfect."""
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(left, None)
    k2, d2 = orb.detectAndCompute(right, None)
    if d1 is None or d2 is None:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    dy = np.array([k1[x.queryIdx].pt[1] - k2[x.trainIdx].pt[1] for x in m])
    dy = np.abs(dy[np.abs(dy) < 8])
    return float(np.median(dy)) if len(dy) > 30 else None


# ---------- pictures ---------------------------------------------------------------------------------------------
def save_jpg(path, img, px, quality=76):
    cv2.imwrite(str(path), cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, quality])


def depth_picture(a):
    d = a["depth"]
    known = np.isfinite(d)
    # warm = near (1.5 m), cool = far (30 m), on a log scale so nearby ground (where rocks matter) gets most colours
    v = np.clip(1 - np.log(np.maximum(np.nan_to_num(d, nan=30), 1.5) / 1.5) / np.log(30 / 1.5), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~known] = 0
    return img


def height_picture(a):
    g, photo = a["ground"], a["left"]
    base = cv2.cvtColor((photo * 0.3).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    known = np.isfinite(g.height)
    v = np.clip(np.nan_to_num(g.height, nan=0) / 0.5, 0, 1)  # 0 to 50 cm above the ground
    heat = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    base[known] = (0.15 * base[known] + 0.85 * heat[known]).astype(np.uint8)
    return base


def ground_overlay(a):
    """Transparent PNG: measured ground coloured by slope, the rover's body greyed out."""
    g = a["ground"]
    rgba = np.zeros((SIZE, SIZE, 4), np.uint8)
    s = g.slope
    for lo, hi, colour in ((0, SLOPE_CAUTION_DEG, (52, 211, 153)), (SLOPE_CAUTION_DEG, SLOPE_LIMIT_DEG, (245, 166, 35)),
                           (SLOPE_LIMIT_DEG, 90, (232, 60, 60))):
        m = (s >= lo) & (s < hi)
        rgba[m] = (*colour, 95)
    rgba[g.rover] = (20, 20, 22, 170)
    small = cv2.resize(rgba, (STEP_PX, STEP_PX), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(small, cv2.COLOR_RGBA2BGRA)


# ---------- words -----------------------------------------------------------------------------------------------
def verdict(g):
    near = [r for r in g.rocks if r.distance_m <= VERDICT_NEAR_M]
    big = [r for r in near if r.hazard]
    slopes = g.slope[np.isfinite(g.slope) & (np.nan_to_num(g.distance, nan=99) <= 8)]
    steep = float((slopes >= SLOPE_LIMIT_DEG).mean()) if len(slopes) else 0.0
    care = float((slopes >= SLOPE_CAUTION_DEG).mean()) if len(slopes) else 0.0
    rocks = [r for r in g.rocks]
    parts = []
    if rocks:
        tallest = max(rocks, key=lambda r: r.height_m)
        parts.append(f"{len(rocks)} rock{'s' if len(rocks) != 1 else ''} over {int(ground.ROCK_MIN_M * 100)} cm within "
                     f"{int(ground.ROCK_RANGE_M)} m; the tallest is {round(tallest.height_m * 100)} cm, {tallest.distance_m:g} m away.")
    else:
        parts.append(f"No rocks over {int(ground.ROCK_MIN_M * 100)} cm within {int(ground.ROCK_RANGE_M)} m.")
    if math.isfinite(g.tilt_deg):
        parts.append(f"The ground ahead tilts {round(g.tilt_deg)}°.")
    if big or steep >= 0.1:
        level_ = "blocked"
        why = (f"a {round(big[0].height_m * 100)} cm rock {big[0].distance_m:g} m away" if big
               else f"ground steeper than {int(SLOPE_LIMIT_DEG)}° close by")
        head = f"Obstacle: {why}."
    elif near or care >= 0.1 or (math.isfinite(g.tilt_deg) and g.tilt_deg >= SLOPE_CAUTION_DEG):
        level_, head = "care", "Drive with care."
    else:
        level_, head = "clear", "Looks clear."
    return level_, head, " ".join(parts)


def orbital_uphill(meta, elev, lat, lon, compass_deg, metres=6.0):
    """(north, east) rise per metre of the orbital elevation model, 6 m ahead of the camera, measured over 16 m:
    the same patch of ground the stereo plane fit sees (3-9 m ahead)."""
    north = metres * math.cos(math.radians(compass_deg))
    east = metres * math.sin(math.radians(compass_deg))
    plat = lat + math.degrees(north / MARS_RADIUS_M)
    plon = lon + math.degrees(east / (MARS_RADIUS_M * math.cos(math.radians(lat))))
    c = int((plon - meta["west"]) / (meta["east"] - meta["west"]) * meta["cols"])
    r = int((meta["north"] - plat) / (meta["north"] - meta["south"]) * meta["rows"])
    if not (2 <= r < meta["rows"] - 2 and 2 <= c < meta["cols"] - 2):
        return None
    span = 4 * meta["cell_m"]
    return (float(elev[r - 2, c] - elev[r + 2, c]) / span, float(elev[r, c + 2] - elev[r, c - 2]) / span)


def to_latlon(lat, lon, north_m, east_m):
    return (round(lat + math.degrees(north_m / MARS_RADIUS_M), 7),
            round(lon + math.degrees(east_m / (MARS_RADIUS_M * math.cos(math.radians(lat)))), 7))


def main():
    stops = json.loads((SRC / "stops.json").read_text())
    meta = json.loads((ROOT / "docs/data/meta.json").read_text())
    elev = np.fromfile(ROOT / "data/planner/elev.f32", np.float32).reshape(meta["rows"], meta["cols"])
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()

    inside = lambda s: meta["south"] < s["lat"] < meta["north"] and meta["west"] < s["lon"] < meta["east"]  # noqa: E731
    views, offsets, tilt_pairs = [], [], []
    for stop in filter(inside, stops):
        best = None
        for pair in stop["pairs"]:
            a = analyse(stop, pair)
            if a is None:
                continue
            score = a["ground"].coverage + (0.1 if pair["direction"] == "ahead" else 0)  # prefer facing the route
            if a["ground"].coverage >= MIN_COVERAGE and (best is None or score > best[0]):
                best = (score, pair, a)
        if best is None:
            continue
        _, pair, a = best
        g, sid = a["ground"], stop["id"]
        off = row_offset(a["left"], a["right"])
        if off is not None:
            offsets.append(off)
        orb = orbital_uphill(meta, elev, stop["lat"], stop["lon"], pair["compass_deg"])
        if orb is not None and math.isfinite(g.tilt_deg):
            tilt_pairs.append((g.uphill, orb))

        save_jpg(OUT / f"{sid}.jpg", a["left"], PHOTO_PX)
        save_jpg(OUT / f"{sid}_right.jpg", a["right"], STEP_PX // 2, 72)
        save_jpg(OUT / f"{sid}_depth.jpg", depth_picture(a), STEP_PX, 74)
        save_jpg(OUT / f"{sid}_height.jpg", height_picture(a), STEP_PX, 74)
        cv2.imwrite(str(OUT / f"{sid}_ground.png"), ground_overlay(a), [cv2.IMWRITE_PNG_COMPRESSION, 9])

        cam_n, cam_e = float(a["cam"][0]), float(a["cam"][1])
        level_, head, detail = verdict(g)
        views.append({
            "id": sid, "sol": stop["sol"], "photo_sol": pair["photo_sol"], "lat": stop["lat"], "lon": stop["lon"],
            "direction": pair["direction"], "compass": pair["compass_deg"], "down": pair["down_deg"],
            "rover_tilt": stop["tilt_deg"], "ground_tilt": round(g.tilt_deg, 1) if math.isfinite(g.tilt_deg) else None,
            "coverage": round(g.coverage, 2), "verdict": {"level": level_, "head": head, "detail": detail},
            "rocks": [{"outline": [[round(x / SIZE, 4), round(y / SIZE, 4)] for x, y in r.outline],
                       "height": r.height_m, "distance": r.distance_m, "width": r.width_m, "hazard": r.hazard,
                       "latlon": to_latlon(stop["lat"], stop["lon"], cam_n + r.north_m, cam_e + r.east_m)}
                      for r in g.rocks[:15]],
            "camera": to_latlon(stop["lat"], stop["lon"], cam_n, cam_e),
            "left_url": pair["left"]["url"], "right_url": pair["right"]["url"],
        })
        orb_deg = math.degrees(math.atan(math.hypot(*orb))) if orb else float("nan")
        print(f"{sid}: {pair['direction']:6s} coverage {g.coverage:.0%} tilt {g.tilt_deg:4.1f} (orbit {orb_deg:4.1f}) "
              f"rocks {len(g.rocks)} -> {level_}", flush=True)

    st = np.array([p[0] for p in tilt_pairs]); ob = np.array([p[1] for p in tilt_pairs])
    deg = lambda v: np.degrees(np.arctan(np.hypot(v[:, 0], v[:, 1])))  # noqa: E731
    steep = np.hypot(ob[:, 0], ob[:, 1]) > np.tan(np.radians(5))
    cos = (st * ob).sum(1) / (np.hypot(st[:, 0], st[:, 1]) * np.hypot(ob[:, 0], ob[:, 1]) + 1e-9)
    checks = {
        "stops": len(views),
        "row_offset_px": round(float(np.median(offsets)), 2) if offsets else None,
        "tilt_vs_orbit_n": len(st),
        "tilt_vs_orbit_r": round(float(np.corrcoef(deg(st), deg(ob))[0, 1]), 2),
        "tilt_vs_orbit_mae_deg": round(float(np.mean(np.abs(deg(st) - deg(ob)))), 1),
        "uphill_agreement_cos": round(float(np.median(cos[steep])), 2),
    }
    out = {
        "limits": {"rock_min_m": ground.ROCK_MIN_M, "rock_hazard_m": ground.ROCK_HAZARD_M,
                   "rock_range_m": ground.ROCK_RANGE_M, "range_m": ground.MAX_RANGE_M,
                   "caution_deg": SLOPE_CAUTION_DEG, "limit_deg": SLOPE_LIMIT_DEG, "baseline_m": 0.42},
        "checks": checks, "views": views,
    }
    (ROOT / "docs/data/eye.json").write_text(json.dumps(out, separators=(",", ":")))
    size = sum(f.stat().st_size for f in OUT.glob("*")) / 1e6
    print(json.dumps(checks, indent=1))
    print(f"{len(views)} stops, {size:.1f} MB of images")


if __name__ == "__main__":
    main()
