// Compare the planner with Curiosity's real drive, and pick the example drives the app opens with.
//
// Usage: node planner/presets.mjs        (after planner/build_costmap.py)
// For every stretch of Curiosity's drive between about 0.8 and 2 km long, plan our three routes between the same
// start and end points, then measure how much of each route lies within 20 m of the path Curiosity drove.
// Writes docs/data/presets.json (the example drives) and prints the overall agreement.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { PROFILES, costLayer, components, nearestOpen, plan, routeStats, workspace } from "../docs/js/planner.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const meta = JSON.parse(readFileSync(join(ROOT, "docs/data/meta.json"), "utf8"));
const raw = (name, Type) => new Type(readFileSync(join(ROOT, "data/planner", name)).buffer.slice(0));
const grid = {
  cols: meta.cols, rows: meta.rows, cellM: meta.cell_m,
  slope: raw("slope.f32", Float32Array), rough: raw("rough.f32", Float32Array),
  clearance: raw("clearance.f32", Float32Array), elev: raw("elev.f32", Float32Array), blocked: raw("blocked.u8", Uint8Array),
};
const NEAR_M = 20;

// waypoint lat/lon -> fractional cell coordinates
const toXY = (w) => [
  (w.lon - meta.west) / (meta.east - meta.west) * meta.cols,
  (meta.north - w.lat) / (meta.north - meta.south) * meta.rows,
];
const way = meta.curiosity.flat().map((w) => ({ ...w, xy: toXY(w) }));
const cum = [0];
for (let k = 1; k < way.length; k++) {
  cum.push(cum[k - 1] + Math.hypot(way[k].xy[0] - way[k - 1].xy[0], way[k].xy[1] - way[k - 1].xy[1]) * grid.cellM);
}

const costs = Object.fromEntries(Object.entries(PROFILES).map(([k, p]) => [k, costLayer(grid, p)]));
const labels = components(grid);
const ws = workspace(grid.cols * grid.rows);

function distToPolyline(px, py, pts) {
  let best = Infinity;
  for (let k = 1; k < pts.length; k++) {
    const [ax, ay] = pts[k - 1], [bx, by] = pts[k];
    const dx = bx - ax, dy = by - ay;
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
    best = Math.min(best, Math.hypot(px - ax - t * dx, py - ay - t * dy));
  }
  return best * grid.cellM;
}

/** Share of a route's length within NEAR_M of Curiosity's path, and the mean gap. */
function agreement(path, curio) {
  let near = 0, total = 0, gap = 0;
  for (let k = 1; k < path.length; k++) {
    const a = path[k - 1], b = path[k];
    const ax = a % grid.cols + 0.5, ay = Math.floor(a / grid.cols) + 0.5;
    const bx = b % grid.cols + 0.5, by = Math.floor(b / grid.cols) + 0.5;
    const seg = Math.hypot(bx - ax, by - ay) * grid.cellM;
    const d = distToPolyline((ax + bx) / 2, (ay + by) / 2, curio);
    total += seg; gap += d * seg;
    if (d <= NEAR_M) near += seg;
  }
  return { share: near / (total || 1), meanGapM: gap / (total || 1) };
}

const cellOf = (w) => Math.floor(w.xy[1]) * grid.cols + Math.floor(w.xy[0]);
const results = [];
for (let i = 0; i < way.length; i += 3) {
  for (let j = i + 1; j < way.length; j++) {
    const along = cum[j] - cum[i];
    if (along < 800) continue;
    if (along > 2000) break;
    const straight = Math.hypot(way[j].xy[0] - way[i].xy[0], way[j].xy[1] - way[i].xy[1]) * grid.cellM;
    if (straight < 0.55 * along) continue; // skip stretches that loop back on themselves
    const a = nearestOpen(grid, cellOf(way[i]), 3);
    if (a < 0) continue;
    const b = nearestOpen(grid, cellOf(way[j]), 3, labels[a], labels);
    if (b < 0) continue;
    const curio = way.slice(i, j + 1).map((w) => w.xy);
    const r = {};
    for (const key of Object.keys(PROFILES)) {
      const res = plan(grid, costs[key], a, b, ws);
      if (!res) break;
      r[key] = { ...routeStats(grid, res.path), ...agreement(res.path, curio) };
    }
    if (Object.keys(r).length !== 3) continue;
    // how different the fastest and safest routes are, for picking an interesting opening example
    const spread = (r.safest.lengthM - r.fastest.lengthM) / r.fastest.lengthM + (r.fastest.maxSlope - r.safest.maxSlope) / 25;
    results.push({ i, j, a, b, along, straight, r, spread });
    j += 5; // move on, so stretches overlap less
  }
}

const median = (xs) => { const s = [...xs].sort((p, q) => p - q); return s[Math.floor(s.length / 2)]; };
const summary = {};
for (const key of Object.keys(PROFILES)) {
  summary[key] = {
    medianShareWithin20m: +median(results.map((x) => x.r[key].share)).toFixed(3),
    medianMeanGapM: +median(results.map((x) => x.r[key].meanGapM)).toFixed(1),
    medianLengthVsCuriosity: +median(results.map((x) => x.r[key].lengthM / x.along)).toFixed(3),
  };
}
console.log(`${results.length} real drives compared (0.8-2 km of Curiosity's path each)`);
console.log(JSON.stringify(summary, null, 1));

// Example drives: the most interesting ones whose real path the planner can follow, spread across the map.
const ranked = results.filter((x) => x.r.safest.share > 0.4).sort((p, q) => q.spread - p.spread);
const picked = [];
for (const x of ranked) {
  if (picked.every((p) => Math.abs(p.i - x.i) > 25 && Math.abs(p.j - x.j) > 25)) picked.push(x);
  if (picked.length === 3) break;
}
const toLatLon = (cell) => {
  const x = cell % grid.cols + 0.5, y = Math.floor(cell / grid.cols) + 0.5;
  return [+(meta.north - y / meta.rows * (meta.north - meta.south)).toFixed(7), +(meta.west + x / meta.cols * (meta.east - meta.west)).toFixed(7)];
};
const presets = picked.map((x) => ({
  label: `Sol ${way[x.i].sol} → ${way[x.j].sol}`,
  solFrom: way[x.i].sol, solTo: way[x.j].sol, from: x.i, to: x.j,
  a: toLatLon(x.a), b: toLatLon(x.b), curiosityM: Math.round(x.along),
  curiosityMaxTilt: Math.max(...way.slice(x.i, x.j + 1).map((w) => w.tilt)),
}));
writeFileSync(join(ROOT, "docs/data/presets.json"), JSON.stringify({ nearM: NEAR_M, drives: results.length, summary, presets }, null, 1));
for (const x of picked) {
  console.log(`preset sols ${way[x.i].sol}-${way[x.j].sol}: curiosity ${Math.round(x.along)} m | ` + Object.entries(x.r).map(([k, v]) =>
    `${k} ${Math.round(v.lengthM)} m, max ${v.maxSlope.toFixed(1)}°, ${Math.round(v.share * 100)}% within 20 m`).join(" | "));
}
