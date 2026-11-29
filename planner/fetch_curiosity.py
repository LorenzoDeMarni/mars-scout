"""Download Curiosity's route and its navigation-camera stereo pairs.

Usage: uv run python planner/fetch_curiosity.py [first_sol] [last_sol]     (default: the planner's map area)

Curiosity's mast carries two navigation cameras 42 cm apart that take each photo at the same instant. For each
rover stop this keeps a few stereo pairs looking at the ground, preferring the one facing the next stop, and
saves both photos plus NASA's calibrated camera model for each (CAHVOR, in the rover's own frame: x forward,
y right, z down). Stops closer than MIN_SPACING_M to the previous kept stop are skipped.

Sources (NASA/JPL-Caltech):
- route:  https://mars.nasa.gov/mmgis-maps/MSL/Layers/json/MSL_waypoints.json
- photos: https://mars.nasa.gov/api/v1/raw_image_items/ (navigation cameras, left and right)

Writes data/curiosity/MSL_waypoints.json, data/curiosity/stereo/<stop>_<direction>_{left,right}.jpg and
data/curiosity/stereo/stops.json. Photo lists are cached in data/curiosity/stereo/index/, so reruns are quick.
"""
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURIOSITY = ROOT / "data/curiosity"
OUT = CURIOSITY / "stereo"
INDEX = OUT / "index"
WAYPOINTS_URL = "https://mars.nasa.gov/mmgis-maps/MSL/Layers/json/MSL_waypoints.json"
API = ("https://mars.nasa.gov/api/v1/raw_image_items/?order=sol+asc&per_page=200&page={page}"
       "&condition_1=msl:mission&condition_2={first}:sol:gte&condition_3={last}:sol:lte&search={camera}")
KEEP = ["site", "drive", "sol", "imageid", "url", "subframe_rect", "scale_factor", "camera_model_component_list",
        "camera_model_type"]
DOWN_DEG = (8, 40)         # cameras looking down at the ground, not at the sky or straight at the deck
MIN_SPACING_M = 15         # skip stops this close to the previous one
PAIRS_PER_STOP = 2         # best few directions per stop; the ground check picks the one that sees most ground
MARS_RADIUS_M = 3_396_190


def get(url, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mars-scout (portfolio project)"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def vec(s):
    return [float(v) for v in s.strip("()").split(",")]


def index(camera, first, last):
    """Every photo from one camera between two sols (cached)."""
    cache = INDEX / f"{camera}_{first}_{last}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    items, page = [], 0
    while True:
        data = json.loads(get(API.format(page=page, first=first, last=last, camera=camera)))
        items += [{k: p[k] for k in KEEP} for p in data["items"]]
        print(f"{camera} sols {first}-{last}: {len(items)} of {data.get('total')}", flush=True)
        if not data.get("more"):
            break
        page += 1
    cache.write_text(json.dumps(items))
    return items


def full_frame(p):
    return p["subframe_rect"] == "(1,1,1024,1024)" and p["scale_factor"] == 1 and "EDR_F" in p["imageid"] \
        and p["camera_model_type"] == "CAHVOR"


def bearing(a, b):
    """Compass bearing in degrees from stop a to stop b (flat approximation, fine over metres)."""
    north = b["lat"] - a["lat"]
    east = (b["lon"] - a["lon"]) * math.cos(math.radians(a["lat"]))
    return math.degrees(math.atan2(east, north)) % 360


def metres(a, b):
    north = math.radians(b["lat"] - a["lat"]) * MARS_RADIUS_M
    east = math.radians(b["lon"] - a["lon"]) * MARS_RADIUS_M * math.cos(math.radians(a["lat"]))
    return math.hypot(north, east)


def direction_name(diff):
    d = (diff + 180) % 360 - 180
    return "ahead" if abs(d) <= 45 else "behind" if abs(d) >= 135 else "right" if d > 0 else "left"


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 3800
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 5073
    INDEX.mkdir(parents=True, exist_ok=True)

    waypoints = get(WAYPOINTS_URL)
    (CURIOSITY / "MSL_waypoints.json").write_bytes(waypoints)
    route = [f["properties"] for f in json.loads(waypoints)["features"]]

    # left photos taken at each stop (site, drive), looking down at the ground
    by_stop = {}
    for p in index("NAV_LEFT_B", first, last + 5):
        if not full_frame(p):
            continue
        a = vec(p["camera_model_component_list"].split(";")[1])  # pointing, rover frame (z down)
        down = math.degrees(math.asin(max(-1.0, min(1.0, a[2]))))
        if DOWN_DEG[0] <= down <= DOWN_DEG[1]:
            by_stop.setdefault((p["site"], p["drive"]), []).append((math.degrees(math.atan2(a[1], a[0])), down, p))

    stops = [s for s in route if first <= s["sol"] <= last]
    chosen, last_kept = [], None
    for i, stop in enumerate(stops):
        photos = by_stop.get((stop["site"], stop["drive"]))
        if not photos or (last_kept and metres(last_kept, stop) < MIN_SPACING_M):
            continue
        heading = bearing(stop, stops[i + 1]) if i + 1 < len(stops) else stop["yaw"] % 360
        ranked = []
        for az_rover, down, p in photos:
            compass = (stop["yaw"] + az_rover) % 360  # rover heading + camera's angle from the rover's nose
            ranked.append((abs((compass - heading + 180) % 360 - 180), compass, down, p))
        ranked.sort(key=lambda r: r[0])
        picks, used = [], set()
        for off, compass, down, p in ranked:
            name = direction_name(compass - heading)
            if name in used:
                continue
            used.add(name)
            picks.append({"direction": name, "compass_deg": round(compass, 1), "down_deg": round(down, 1), "left": p})
            if len(picks) == PAIRS_PER_STOP:
                break
        chosen.append({"stop": stop, "heading": heading, "picks": picks})
        last_kept = stop
    print(f"{len(chosen)} stops kept from {len(stops)} (at least {MIN_SPACING_M} m apart)")

    # matching right photos: same name with NRB, found in that sol's right-camera list
    need = {}
    for c in chosen:
        for pk in c["picks"]:
            need.setdefault(pk["left"]["sol"], set()).add(pk["left"]["imageid"].replace("NLB_", "NRB_", 1))
    rights = {}

    def right_for_sol(sol):
        return sol, {p["imageid"]: p for p in index("NAV_RIGHT_B", sol, sol) if p["imageid"] in need[sol]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for sol, found in pool.map(right_for_sol, sorted(need)):
            rights.update(found)

    result, downloads = [], []
    for c in chosen:
        stop = c["stop"]
        sid = f"sol{stop['sol']}_{stop['RMC']}"
        pairs = []
        for pk in c["picks"]:
            left = pk["left"]
            right = rights.get(left["imageid"].replace("NLB_", "NRB_", 1))
            if not right or not full_frame(right):
                continue
            files = {side: f"{sid}_{pk['direction']}_{side}.jpg" for side in ("left", "right")}
            pairs.append({"direction": pk["direction"], "compass_deg": pk["compass_deg"], "down_deg": pk["down_deg"],
                          "photo_sol": left["sol"],
                          **{side: {"file": files[side], "id": p["imageid"], "url": p["url"],
                                    "model": p["camera_model_component_list"]}
                             for side, p in (("left", left), ("right", right))}})
            downloads += [(OUT / files["left"], left["url"]), (OUT / files["right"], right["url"])]
        if not pairs:
            continue
        result.append({"id": sid, "sol": stop["sol"], "lat": stop["lat"], "lon": stop["lon"],
                       "elevation_m": stop["elev_geoid"], "roll_deg": stop["roll"], "pitch_deg": stop["pitch"],
                       "yaw_deg": stop["yaw"], "tilt_deg": stop["tilt"], "heading_to_next_deg": round(c["heading"], 1),
                       "pairs": pairs})

    def download(job):
        path, url = job
        if not path.exists():
            path.write_bytes(get(url))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, downloads))
    (OUT / "stops.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {len(result)} stops with {sum(len(s['pairs']) for s in result)} stereo pairs to {OUT / 'stops.json'}")


if __name__ == "__main__":
    main()
