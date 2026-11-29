// Planner tests. Run: node --test tests/
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  PROFILES, DEFAULT_WEIGHTS, components, costLayer, nearestOpen, plan, recommend, routeStats, workspace, Heap,
} from "../docs/js/planner.js";

function grid(cols, rows, { blocked = [], slope = () => 0, rough = () => 0.05, cellM = 4 } = {}) {
  const n = cols * rows;
  const g = {
    cols, rows, cellM,
    slope: new Float32Array(n), rough: new Float32Array(n), clearance: new Float32Array(n).fill(100),
    elev: new Float32Array(n), blocked: new Uint8Array(n),
  };
  for (let i = 0; i < n; i++) {
    const x = i % cols, y = Math.floor(i / cols);
    g.slope[i] = slope(x, y); g.rough[i] = rough(x, y); g.elev[i] = y;
  }
  for (const [x, y] of blocked) g.blocked[y * cols + x] = 1;
  return g;
}
const at = (g, x, y) => y * g.cols + x;
const xy = (g, i) => [i % g.cols, Math.floor(i / g.cols)];
const fastest = (g) => costLayer(g, PROFILES.fastest);

test("straight line on open ground is the straight-line distance", () => {
  const g = grid(30, 10);
  const r = plan(g, fastest(g), at(g, 0, 5), at(g, 29, 5));
  assert.equal(r.cost, 29 * 4);
  assert.deepEqual(xy(g, r.path[0]), [0, 5]);
  assert.deepEqual(xy(g, r.path.at(-1)), [29, 5]);
});

test("knight moves make a 2:1 diagonal a single straight segment", () => {
  const g = grid(30, 30);
  const r = plan(g, fastest(g), at(g, 0, 0), at(g, 20, 10));
  assert.ok(Math.abs(r.cost - Math.hypot(20, 10) * 4) < 1e-9);
});

test("route goes through the only gap in a wall", () => {
  const wall = [];
  for (let y = 0; y < 20; y++) if (y !== 15) wall.push([10, y]);
  const g = grid(21, 20, { blocked: wall });
  const r = plan(g, fastest(g), at(g, 0, 2), at(g, 20, 2));
  assert.ok(r, "a route exists");
  assert.ok([...r.path].some((i) => xy(g, i)[0] === 10 && xy(g, i)[1] === 15), "passes the gap");
  assert.ok(![...r.path].some((i) => g.blocked[i]), "never on a blocked cell");
});

test("no route when the goal is walled off, and regions agree", () => {
  const wall = [];
  for (let y = 0; y < 10; y++) wall.push([5, y]);
  const g = grid(11, 10, { blocked: wall });
  assert.equal(plan(g, fastest(g), at(g, 0, 0), at(g, 10, 9)), null);
  const labels = components(g);
  assert.notEqual(labels[at(g, 0, 0)], labels[at(g, 10, 9)]);
  assert.equal(labels[at(g, 0, 0)], labels[at(g, 4, 9)]);
  assert.equal(labels[at(g, 5, 3)], -1);
});

test("never cuts a corner between two blocked cells", () => {
  // diagonal gap: (1,0) and (0,1) blocked, so (0,0) -> (1,1) must not be taken directly
  const g = grid(3, 3, { blocked: [[1, 0], [0, 1]] });
  assert.equal(plan(g, fastest(g), at(g, 0, 0), at(g, 2, 2)), null);
});

test("a knight move can't jump over a blocked cell", () => {
  const g = grid(3, 2, { blocked: [[1, 0], [1, 1]] });
  assert.equal(plan(g, fastest(g), at(g, 0, 0), at(g, 2, 1)), null);
});

test("blocked start or goal gives no route", () => {
  const g = grid(5, 5, { blocked: [[4, 4]] });
  assert.equal(plan(g, fastest(g), at(g, 0, 0), at(g, 4, 4)), null);
});

test("safest detours around a steep hill that fastest drives straight over", () => {
  // a 22 degree band across the middle, except near the bottom edge
  const g = grid(40, 30, { slope: (x, y) => (x >= 18 && x <= 22 && y < 24 ? 22 : 2) });
  const a = at(g, 2, 5), b = at(g, 37, 5);
  const f = plan(g, fastest(g), a, b);
  const s = plan(g, costLayer(g, PROFILES.safest), a, b);
  const fs = routeStats(g, f.path), ss = routeStats(g, s.path);
  assert.equal(fs.maxSlope, 22);
  assert.equal(ss.maxSlope, 2);
  assert.ok(ss.lengthM > fs.lengthM);
  const rec = recommend({ fastest: fs, safest: ss, smoothest: ss });
  assert.equal(rec.key, "safest");
  assert.match(rec.sentence, /tops out at 2° instead of 22°/);
});

test("smoothest avoids a rough patch", () => {
  const g = grid(40, 30, { rough: (x, y) => (x >= 15 && x <= 25 && y < 22 ? 0.4 : 0.05) });
  const a = at(g, 2, 5), b = at(g, 37, 5);
  const m = plan(g, costLayer(g, PROFILES.smoothest), a, b);
  assert.ok(routeStats(g, m.path).roughMean < 0.1);
});

test("A* matches brute-force Dijkstra on random terrain", () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  const ws = workspace(25 * 25);
  for (let trial = 0; trial < 300; trial++) {
    const blocked = [];
    for (let y = 0; y < 25; y++) for (let x = 0; x < 25; x++) if (rand() < 0.25) blocked.push([x, y]);
    const slopes = Array.from({ length: 625 }, () => rand() * 24);
    const g = grid(25, 25, { blocked, slope: (x, y) => slopes[y * 25 + x] });
    const cost = costLayer(g, PROFILES.safest);
    const a = Math.floor(rand() * 625), b = Math.floor(rand() * 625);
    const got = plan(g, cost, a, b, ws);
    const want = dijkstra(g, cost, a, b);
    if (want === Infinity) assert.equal(got, null, `trial ${trial}`);
    else assert.ok(Math.abs(got.cost - want) < 1e-6, `trial ${trial}: ${got?.cost} vs ${want}`);
  }
});

test("nearestOpen snaps to the closest open cell, optionally within a region", () => {
  const g = grid(9, 9, { blocked: [[4, 4], [3, 4], [5, 4], [4, 3], [4, 5]] });
  const s = nearestOpen(g, at(g, 4, 4));
  const [x, y] = xy(g, s);
  assert.equal(Math.abs(x - 4) + Math.abs(y - 4), 2, "a diagonal neighbour, distance sqrt(2)");
  assert.equal(nearestOpen(g, at(g, 0, 0)), at(g, 0, 0));
  const tiny = grid(3, 3, { blocked: [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2]] });
  assert.equal(nearestOpen(tiny, 4, 5), -1);
});

test("route stats: length, tilt, climb", () => {
  const g = grid(10, 10, { slope: (x) => x });
  const r = plan(g, fastest(g), at(g, 0, 0), at(g, 9, 0));
  const s = routeStats(g, r.path);
  assert.equal(s.lengthM, 36);
  assert.equal(s.maxSlope, 9);
  assert.equal(s.climbM, 0);
  const up = plan(g, fastest(g), at(g, 0, 0), at(g, 0, 9));
  assert.equal(routeStats(g, up.path).climbM, 9);
});

test("all three routes nearly identical are reported as agreeing", () => {
  const s = { lengthM: 1000, maxSlope: 8, cautionM: 0, minClearance: 50 };
  const rec = recommend({ fastest: s, safest: { ...s, lengthM: 1010 }, smoothest: s });
  assert.match(rec.sentence, /All three routes agree/);
});

test("heap pops in priority order", () => {
  const h = new Heap(2);
  const vals = [5, 3, 9, 1, 7, 1, 8, 2];
  vals.forEach((v, i) => h.push(i, v));
  const out = [];
  while (h.size) out.push(vals[h.pop()]);
  assert.deepEqual(out, [...vals].sort((a, b) => a - b));
});

test("weights are what the app documents", () => {
  assert.equal(DEFAULT_WEIGHTS.slopeLimit, 25);
});

// Plain Dijkstra with the same move set and edge costs, for checking A*.
function dijkstra(g, cost, a, b) {
  const n = g.cols * g.rows;
  const dist = new Float64Array(n).fill(Infinity);
  const done = new Uint8Array(n);
  if (!Number.isFinite(cost[a]) || !Number.isFinite(cost[b])) return Infinity;
  dist[a] = 0;
  const moves = [];
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) moves.push([dx, dy, 1, []]);
  for (const [dx, dy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) moves.push([dx, dy, Math.SQRT2, [[dx, 0], [0, dy]]]);
  for (const [dx, dy] of [[2, 1], [2, -1], [-2, 1], [-2, -1]]) moves.push([dx, dy, Math.sqrt(5), [[dx / 2, 0], [dx / 2, dy]]]);
  for (const [dx, dy] of [[1, 2], [-1, 2], [1, -2], [-1, -2]]) moves.push([dx, dy, Math.sqrt(5), [[0, dy / 2], [dx, dy / 2]]]);
  for (;;) {
    let i = -1, best = Infinity;
    for (let k = 0; k < n; k++) if (!done[k] && dist[k] < best) { best = dist[k]; i = k; }
    if (i === -1 || i === b) break;
    done[i] = 1;
    const x = i % g.cols, y = Math.floor(i / g.cols);
    for (const [dx, dy, len, via] of moves) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= g.cols || ny >= g.rows) continue;
      const j = ny * g.cols + nx;
      const cs = [cost[i], cost[j], ...via.map(([vx, vy]) => cost[(y + vy) * g.cols + (x + vx)])];
      if (cs.some((c) => !Number.isFinite(c))) continue;
      const nd = dist[i] + len * g.cellM * (cs.reduce((p, c) => p + c, 0) / cs.length);
      if (nd < dist[j]) dist[j] = nd;
    }
  }
  return dist[b];
}
