// Rover route planning on a terrain grid. Pure functions, no DOM: used by the web worker and by the tests.
//
// The grid is row-major, `cols` x `rows` cells of `cellM` metres. Per cell:
//   slope (deg), rough (m), clearance (m to the nearest blocked cell), elev (m), blocked (1 = impassable).
// A route is a list of cell indices. Moves go to the 8 neighbours plus the 8 "knight" cells (16 directions),
// which gives much straighter lines than 8 directions. A move may not clip a blocked cell on the way.

const SQRT2 = Math.SQRT2;
const SQRT5 = Math.sqrt(5);

// [dx, dy, length in cells, cells passed through on the way (relative to the start)]
const MOVES = [];
for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) MOVES.push([dx, dy, 1, []]);
for (const [dx, dy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) MOVES.push([dx, dy, SQRT2, [[dx, 0], [0, dy]]]);
for (const [dx, dy] of [[2, 1], [2, -1], [-2, 1], [-2, -1]]) MOVES.push([dx, dy, SQRT5, [[dx / 2, 0], [dx / 2, dy]]]);
for (const [dx, dy] of [[1, 2], [-1, 2], [1, -2], [-1, -2]]) MOVES.push([dx, dy, SQRT5, [[0, dy / 2], [dx, dy / 2]]]);

/** Cost per metre for each route style. All are >= 1, so straight-line distance is an admissible heuristic. */
export const PROFILES = {
  fastest: {
    label: "Fastest",
    blurb: "Shortest drivable path.",
    cost: () => 1,
  },
  safest: {
    label: "Safest",
    blurb: "Keeps tilt low and stays away from drop-offs.",
    // steeper ground costs more (quadratically), and so does anything within 24 m of a blocked cell
    cost: (g, i, k) => 1 + k.slopeWeight * (g.slope[i] / k.slopeLimit) ** 2
      + k.edgeWeight * Math.max(0, 1 - g.clearance[i] / k.edgeM),
  },
  smoothest: {
    label: "Smoothest",
    blurb: "Avoids rough, rocky ground that wears the wheels.",
    cost: (g, i, k) => 1 + k.roughWeight * Math.max(0, g.rough[i] / k.roughRef - 1) ** 2
      + 0.5 * (g.slope[i] / k.slopeLimit) ** 2,
  },
};

export const DEFAULT_WEIGHTS = {
  slopeLimit: 25, slopeWeight: 6, edgeWeight: 3, edgeM: 24, roughRef: 0.1, roughWeight: 4,
};

/** Precompute a Float32Array of cost-per-metre for one profile (Infinity on blocked cells). */
export function costLayer(grid, profile, weights = DEFAULT_WEIGHTS) {
  const n = grid.cols * grid.rows;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = grid.blocked[i] ? Infinity : profile.cost(grid, i, weights);
  return out;
}

/** Label 4-connected open regions. Two cells can be joined by a route iff they share a label. */
export function components(grid) {
  const { cols, rows, blocked } = grid;
  const label = new Int32Array(cols * rows).fill(-1);
  const stack = new Int32Array(cols * rows);
  let next = 0;
  for (let s = 0; s < label.length; s++) {
    if (blocked[s] || label[s] !== -1) continue;
    let top = 0;
    stack[top++] = s;
    label[s] = next;
    while (top) {
      const i = stack[--top];
      const x = i % cols, y = (i - x) / cols;
      const nb = [x > 0 ? i - 1 : -1, x < cols - 1 ? i + 1 : -1, y > 0 ? i - cols : -1, y < rows - 1 ? i + cols : -1];
      for (const j of nb) {
        if (j >= 0 && !blocked[j] && label[j] === -1) { label[j] = next; stack[top++] = j; }
      }
    }
    next++;
  }
  return label;
}

/** Nearest open cell to `idx` (itself if open), optionally limited to one region. -1 if none within maxR cells. */
export function nearestOpen(grid, idx, maxR = 25, region = null, labels = null) {
  const { cols, rows, blocked } = grid;
  const ok = (i) => !blocked[i] && (region === null || labels[i] === region);
  if (ok(idx)) return idx;
  const x0 = idx % cols, y0 = (idx - x0) / cols;
  let best = -1, bestD = Infinity;
  for (let r = 1; r <= maxR; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue; // ring only
        const x = x0 + dx, y = y0 + dy;
        if (x < 0 || y < 0 || x >= cols || y >= rows) continue;
        const i = y * cols + x;
        const d = dx * dx + dy * dy;
        if (d < bestD && ok(i)) { best = i; bestD = d; }
      }
    }
    if (best !== -1 && bestD <= r * r) return best; // nothing in a later ring can be closer
  }
  return best;
}

/** Reusable search memory, so planning many routes doesn't reallocate millions of entries each time. */
export function workspace(n) {
  return { g: new Float64Array(n), parent: new Int32Array(n), seen: new Uint32Array(n), done: new Uint32Array(n), gen: 0, heap: new Heap(1 << 16) };
}

/**
 * A* from `start` to `goal` over a cost layer. Returns { path: Int32Array (start..goal), cost } or null.
 * Edge cost = metres x mean cost-per-metre of the cells the move touches.
 */
export function plan(grid, cost, start, goal, ws = workspace(grid.cols * grid.rows)) {
  const { cols, rows, cellM } = grid;
  if (!Number.isFinite(cost[start]) || !Number.isFinite(cost[goal])) return null;
  if (start === goal) return { path: Int32Array.of(start), cost: 0 };
  const gen = ++ws.gen;
  const { g, parent, seen, done, heap } = ws;
  heap.clear();
  const gx = goal % cols, gy = (goal - gx) / cols;
  const h = (i) => { const x = i % cols, y = (i - x) / cols; return Math.hypot(x - gx, y - gy) * cellM; };
  g[start] = 0; parent[start] = -1; seen[start] = gen;
  heap.push(start, h(start));
  while (heap.size) {
    const i = heap.pop();
    if (done[i] === gen) continue;
    done[i] = gen;
    if (i === goal) break;
    const x = i % cols, y = (i - x) / cols;
    const ci = cost[i];
    for (let m = 0; m < MOVES.length; m++) {
      const [dx, dy, len, via] = MOVES[m];
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
      const j = ny * cols + nx;
      if (done[j] === gen) continue;
      const cj = cost[j];
      if (!Number.isFinite(cj)) continue;
      let sum = ci + cj, count = 2, clear = true;
      for (let v = 0; v < via.length; v++) {
        const c = cost[(y + via[v][1]) * cols + (x + via[v][0])];
        if (!Number.isFinite(c)) { clear = false; break; }
        sum += c; count++;
      }
      if (!clear) continue;
      const ng = g[i] + len * cellM * (sum / count);
      if (seen[j] !== gen || ng < g[j]) {
        seen[j] = gen; g[j] = ng; parent[j] = i;
        heap.push(j, ng + h(j));
      }
    }
  }
  if (done[goal] !== gen) return null;
  const out = [];
  for (let i = goal; i !== -1; i = parent[i]) out.push(i);
  return { path: Int32Array.from(out.reverse()), cost: g[goal] };
}

/** Distance, tilt, roughness and elevation along a route, plus a profile for charts. */
export function routeStats(grid, path, caution = 15) {
  const { cols, cellM, slope, rough, clearance, elev } = grid;
  let length = 0, maxSlope = 0, slopeSum = 0, roughSum = 0, cautionM = 0, climb = 0, descent = 0;
  let minClear = Infinity;
  const profile = [];
  for (let k = 0; k < path.length; k++) {
    const i = path[k];
    let seg = 0;
    if (k > 0) {
      const p = path[k - 1];
      seg = Math.hypot((i % cols) - (p % cols), Math.floor(i / cols) - Math.floor(p / cols)) * cellM;
      length += seg;
      const dz = elev[i] - elev[p];
      if (dz > 0) climb += dz; else descent -= dz;
    }
    maxSlope = Math.max(maxSlope, slope[i]);
    // weight averages by the distance each cell represents
    const w = k === 0 ? 0 : seg;
    slopeSum += slope[i] * w; roughSum += rough[i] * w;
    if (slope[i] > caution) cautionM += w;
    minClear = Math.min(minClear, clearance[i]);
    profile.push({ d: length, elev: elev[i], slope: slope[i] });
  }
  const L = length || 1;
  return {
    lengthM: length, maxSlope, meanSlope: slopeSum / L, roughMean: roughSum / L,
    cautionM, cautionShare: cautionM / L, minClearance: minClear, climbM: climb, descentM: descent, profile,
  };
}

/** Pick the route to recommend and explain the trade-off in one plain sentence. */
export function recommend(stats, caution = 15) {
  const { fastest: f, safest: s, smoothest: m } = stats;
  const pct = (a, b) => Math.round((a / b - 1) * 100);
  const deg = (v) => `${Math.round(v)}°`;
  const metres = (v) => (v >= 1000 ? `${(v / 1000).toFixed(2)} km` : `${Math.round(v / 10) * 10} m`);
  const nearlySame = (a, b) => Math.abs(a.lengthM - b.lengthM) / b.lengthM < 0.03 && Math.abs(a.maxSlope - b.maxSlope) < 1.5;
  if (nearlySame(s, f) && nearlySame(m, f)) {
    return { key: "fastest", sentence: `All three routes agree: the direct path is already gentle, topping out at ${deg(f.maxSlope)}.` };
  }
  if (f.maxSlope <= caution && pct(s.lengthM, f.lengthM) > 25) {
    return { key: "fastest", sentence: `The direct route never goes above ${deg(f.maxSlope)}, so the ${metres(s.lengthM - f.lengthM)} detour of the safest route isn't worth it.` };
  }
  const extra = s.lengthM - f.lengthM;
  const steeper = f.maxSlope - s.maxSlope;
  let sentence;
  if (extra < 20) {
    sentence = `Safest is almost as short as fastest and keeps the tilt under ${deg(s.maxSlope)}.`;
  } else if (steeper >= 2) {
    sentence = `Safest adds ${metres(extra)} (+${pct(s.lengthM, f.lengthM)}%) but tops out at ${deg(s.maxSlope)} instead of ${deg(f.maxSlope)}`
      + (f.cautionM > 20 ? `, and skips ${metres(f.cautionM)} of slopes above ${caution}°.` : ".");
  } else {
    sentence = `Safest adds ${metres(extra)} (+${pct(s.lengthM, f.lengthM)}%) to keep further from drop-offs, with at least ${Math.round(s.minClearance)} m to the nearest one.`;
  }
  return { key: "safest", sentence };
}

/** Binary min-heap of (index, priority), growing as needed. */
export class Heap {
  constructor(cap) { this.idx = new Int32Array(cap); this.pri = new Float64Array(cap); this.size = 0; }
  clear() { this.size = 0; }
  push(i, p) {
    if (this.size === this.idx.length) {
      const idx = new Int32Array(this.size * 2); idx.set(this.idx); this.idx = idx;
      const pri = new Float64Array(this.size * 2); pri.set(this.pri); this.pri = pri;
    }
    let k = this.size++;
    const { idx, pri } = this;
    while (k > 0) {
      const up = (k - 1) >> 1;
      if (pri[up] <= p) break;
      idx[k] = idx[up]; pri[k] = pri[up]; k = up;
    }
    idx[k] = i; pri[k] = p;
  }
  pop() {
    const { idx, pri } = this;
    const top = idx[0];
    const lastI = idx[--this.size], lastP = pri[this.size];
    let k = 0;
    const n = this.size;
    while (true) {
      let c = 2 * k + 1;
      if (c >= n) break;
      if (c + 1 < n && pri[c + 1] < pri[c]) c++;
      if (pri[c] >= lastP) break;
      idx[k] = idx[c]; pri[k] = pri[c]; k = c;
    }
    idx[k] = lastI; pri[k] = lastP;
    return top;
  }
}
