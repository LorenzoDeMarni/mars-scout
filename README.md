# Mars Rover Route Planner

**Pick two points on Mars. Get three routes for NASA's Curiosity rover, and the one to take.**

The planner works on Mount Sharp in Gale Crater, where Curiosity is driving right now. It plans from NASA's 1 m orbital elevation data, runs entirely in the browser, and is checked against where the real rover drove.

[**Open the planner**](https://lorenzodemarni.github.io/mars-scout/)

[![The planner: three routes between two points on Mount Sharp, with Curiosity's real path for comparison](docs/img/screenshot.jpg)](https://lorenzodemarni.github.io/mars-scout/)

## What it does

1. **Click a start and a destination** anywhere in a 4 × 4 km area of Mount Sharp.
2. **Three routes appear**, each with its distance, steepest tilt and driving time:
   - **Fastest:** the shortest drivable path.
   - **Safest:** low tilt, away from drop-offs.
   - **Smoothest:** avoids rough ground that wears the wheels.
3. **It recommends one, in plain words.** For example: *"Take Safest. Safest adds 100 m (+11%) but tops out at 12° instead of 25°, and skips 290 m of slopes above 15°."*

You can drag the pins, replay real Curiosity drives, follow the height and tilt along a route, and open 242 of Curiosity's camera stops to see the ground measured in 3D through its own stereo cameras: every rock over 20 cm outlined with its height in centimetres.

## How it works

### 1. Map the ground from orbit

NASA's Mars Reconnaissance Orbiter photographed this area in stereo, and USGS turned the pairs into a 1 m elevation model. `planner/` reads a 4 × 4 km window of it (16 million points) and splits it into a million 4 m cells, about one rover footprint each. Every cell is judged on a 6 m patch of ground around it:

| Measure | How | Why it matters |
|---|---|---|
| **Tilt** | slope of the best-fit plane through the patch | the angle the rover's body would sit at |
| **Roughness** | RMS height of the ground around that plane | bumpy ground wears the wheels |
| **Ledges** | biggest jump between neighbouring 1 m points, with the plane's tilt removed | steps the wheels can't climb |

A cell is **blocked** if it is steeper than 25° or has a ledge of about 0.65 m. Curiosity was built to survive a 45° tilt and to climb 65 cm obstacles, so these limits keep a margin. Every cell also stores its distance to the nearest blocked cell. Blocked ground (red) is the flanks of buttes and ridges; Curiosity's real path (white) threads between them:

![Hazard map of the 4 x 4 km area: blocked ground in red, steep ground in amber, Curiosity's real path in white](docs/img/costmap.jpg)

### 2. Plan three ways

The browser runs an A* search three times over the million cells (`docs/js/planner.js`), in a web worker so the page never freezes:
- Moves go in **16 directions** (the 8 neighbours plus "knight" moves), so routes run straight instead of zigzagging.
- A move can't clip the corner of a blocked cell.
- Each route style uses a different cost per metre, which is what makes the routes differ. Fastest counts distance only, Safest charges extra for tilt and for ground near drop-offs, and Smoothest charges extra for roughness.
- Snapping to drivable ground and detecting unreachable destinations are both instant, because open regions are labelled in advance.

Planning all three routes takes about 40 ms.

### 3. Check it against the real rover

Curiosity drove through this area between sols 3808 and 5073. Its recorded positions and tilt let the map be tested against reality:

| Check | Result |
|---|---|
| Curiosity positions on ground this map rates drivable (within one 4 m cell) | **345 of 346** (the exception is on the map's edge) |
| Slope from orbit vs the tilt Curiosity measured on the ground | correlation **0.56**, **3°** apart on average |
| Curiosity's typical pace here, used for driving time | **24 m** per driving sol (median of 335 sols) |

Curiosity's own route isn't treated as the right answer, because it detours for science stops. Across **677** real drives of 0.8–2 km, the planner's routes are a median **72–78%** of the length Curiosity drove. The app still shows the real path next to the planned routes, and says which route follows it most closely.

### 4. Look through the rover's own eyes (stereo vision, no machine learning)

Orbit can't see rocks smaller than about a metre, so real rovers also check the ground with their cameras, and Curiosity's own hazard avoidance does it with stereo vision. Its mast carries two navigation cameras 42 cm apart that take each photo at the same instant. At 242 of its stops, `planner/rover_eye.py` turns that pair into a 3D map of the ground:

![The four steps at one stop: the left and right photos, depth from matching them, height above the ground, and the rocks found with their heights and the ground coloured by slope](docs/img/rovers-eye.jpg)

1. **Line the photos up.** NASA publishes a calibrated camera model for every photo (CAHVOR: centre, axis, image vectors and lens distortion). `planner/stereo.py` re-projects both photos onto one shared, distortion-free camera, so the same spot sits on the same row in both.
2. **Match every pixel** with OpenCV's semi-global block matching. How far a pixel shifts between the two photos gives its distance (distance = focal length × 42 cm ÷ shift), and from that a 3D point.
3. **Level the points** with the rover's tilt sensor (its roll, pitch and heading), so "up" is really up.
4. **Find the ground under everything** (`planner/ground.py`). On a 25 cm grid, take the lower heights in each cell, use a morphological opening to remove bumps narrower than 2 m (rocks), then fit a small tilted plane around every cell. That gives the ground surface and its slope.
5. **Measure rocks.** Connected patches standing more than 20 cm above that ground, with measured ground beneath them, are rocks; their height is measured in centimetres. Rocks over 40 cm, close to the height of Curiosity's 50 cm wheels, count as obstacles. The rover's own body is masked using its known shape.
6. **Explain it.** The app shows each step as a tab (photos, depth, height, hazards), with a one-line verdict such as *"Drive with care. 5 rocks over 20 cm within 10 m; the tallest is 43 cm, 6.3 m away."*

**Checks.** The two photos line up to a median of **0.0 px** across all 242 pairs. The ground slope measured by the cameras agrees with the orbital elevation model at the same spot:

| Check (241 stops) | Result |
|---|---|
| Uphill direction, cameras vs orbit | the same (median cosine **0.99**) |
| Slope, cameras vs orbit | correlation **0.82**, **1.5°** apart on average |

The same test settled which way NASA's roll and pitch angles turn: levelled the other way, the cameras' uphill direction points opposite to orbit's.

The tests prove the geometry on known answers:
- the rectification is checked against NASA's real camera models;
- a ray-traced synthetic scene must give back a 30 cm rock as 30 ± 6 cm at the right distance, and a 12° slope as 12°.

## Limits

- Rocks smaller than about a metre are invisible from orbit; the stereo views only cover Curiosity's own stops.
- Stereo depth gets coarser with distance, so rocks are measured within 10 m and slopes within 15 m. Smooth sand, the sky and ground only one camera sees give no match and stay unmeasured.
- Rock heights have not been checked against hand-measured rocks, only against synthetic scenes.
- The 25° and 15° limits and the ledge height are assumptions, chosen from Curiosity's published capabilities.
- Slope from orbit only moderately matches the tilt measured on the ground (correlation 0.56).
- Driving time is an estimate from Curiosity's median pace here. Rovers don't drive every sol.
- This is a portfolio project, not a NASA tool.

## Data

| Data | Source |
|---|---|
| Elevation | [MSL Gale DEM mosaic, 1 m](https://astrogeology.usgs.gov/search/map/mars_msl_gale_merged_dem_1m_v3), from HiRISE stereo (USGS Astrogeology) |
| Basemap | HiRISE and CTX mosaics via [NASA Mars Trek](https://trek.nasa.gov/mars/) |
| Rover positions and tilt | [Curiosity waypoints](https://mars.nasa.gov/mmgis-maps/MSL/Layers/json/MSL_waypoints.json) (NASA/JPL-Caltech) |
| Stereo photos and camera models | [Curiosity raw images](https://mars.nasa.gov/msl/multimedia/raw-images/), left and right navigation cameras, with their CAHVOR models |

## Run it yourself

The site is static: serve `docs/` with any web server.

```bash
python3 -m http.server 8765 --directory docs   # then open http://localhost:8765
```

To rebuild the data, you need [uv](https://docs.astral.sh/uv/) and Python 3.12:

```bash
uv sync
uv run python planner/fetch_curiosity.py   # Curiosity's route, stereo photo pairs and camera models (NASA), ~20 min
uv run python planner/fetch_terrain.py     # 4 x 4 km of the 1 m elevation model (USGS), read over HTTP
uv run python planner/build_costmap.py     # cost layers, hazard overlay, checks against Curiosity
node planner/presets.mjs                   # compare with Curiosity's drives, pick the example drives
uv run python planner/rover_eye.py         # stereo depth, rocks and slopes at every camera stop, ~5 min
```

## Tests

```bash
uv run pytest                                # terrain layers, stereo geometry and rock measuring on known answers
node --test tests/planner.test.mjs           # planner, including A* vs brute-force Dijkstra on 300 random maps
node tools/check.mjs http://127.0.0.1:8765/  # the whole app in headless Chrome: clicks, drags, phone layout
```

GitHub Actions runs all three on every push.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | The web app (GitHub Pages): `js/planner.js` is the A* planner, `js/worker.js` runs it, `js/app.js` is the interface |
| `docs/data/` | Terrain grid, hazard overlay, Curiosity's path, example drives and rover's-eye views, all generated by `planner/` |
| `planner/` | Data pipeline: downloads, orbital cost layers (`terrain.py`), stereo geometry (`stereo.py`), rocks and slopes (`ground.py`) |
| `tests/`, `tools/` | Unit tests and the end-to-end browser check |

## History

This started as **Scout Ahead**, my NASA Space Apps Challenge 2026 entry: a walking planner for astronauts that replayed one of Curiosity's drives and labelled its photos with a terrain segmentation model. Version 2 rebuilds it as a rover route planner: you choose the points, the planner works over the whole area, and the results are checked against the real rover. The segmentation model, trained on crowd-labelled photos from early in the mission, didn't transfer to the terrain here, so it was replaced by stereo geometry, which measures rocks in centimetres and can be checked.

Built with Python, NumPy, OpenCV, rasterio, Leaflet and plain JavaScript. Built with AI coding assistance, under the author's direction. No AI-generated images are used; every photo is NASA's.
