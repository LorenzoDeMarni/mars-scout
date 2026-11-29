// Runs the route searches off the main thread so the page never freezes.
// Messages in:  {type: "init", grid} once, then {type: "plan", id, a, b, caution} (a, b = cell indices)
// Messages out: {type: "ready"}, {type: "result", id, a, b, routes, rec, ms} or {type: "result", id, error}
import { PROFILES, components, costLayer, nearestOpen, plan, recommend, routeStats, workspace } from "./planner.js";

const SNAP_CELLS = 25; // a click on blocked ground moves to the nearest drivable cell within 100 m
let grid, costs, labels, ws;

self.onmessage = ({ data: m }) => {
  try {
    if (m.type === "init") {
      grid = m.grid;
      costs = Object.fromEntries(Object.entries(PROFILES).map(([key, p]) => [key, costLayer(grid, p)]));
      labels = components(grid);
      ws = workspace(grid.cols * grid.rows);
      self.postMessage({ type: "ready" });
      return;
    }
    if (m.type !== "plan") return;
    const t0 = performance.now();
    const a = nearestOpen(grid, m.a, SNAP_CELLS);
    if (a < 0) {
      self.postMessage({ type: "result", id: m.id, error: "start-blocked", a: m.a, b: m.b });
      return;
    }
    const b = nearestOpen(grid, m.b, SNAP_CELLS, labels[a], labels);
    if (b < 0) {
      const anywhere = nearestOpen(grid, m.b, SNAP_CELLS);
      self.postMessage({ type: "result", id: m.id, error: "unreachable", a, b: anywhere >= 0 ? anywhere : m.b });
      return;
    }
    if (a === b) {
      self.postMessage({ type: "result", id: m.id, error: "same", a, b });
      return;
    }
    const routes = {};
    for (const key of Object.keys(PROFILES)) {
      const r = plan(grid, costs[key], a, b, ws);
      if (!r) throw new Error(`no ${key} route between cells in the same region`);
      routes[key] = { path: r.path, stats: routeStats(grid, r.path, m.caution) };
    }
    const stats = Object.fromEntries(Object.entries(routes).map(([key, r]) => [key, r.stats]));
    const rec = recommend(stats, m.caution);
    self.postMessage({ type: "result", id: m.id, a, b, routes, rec, ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ type: "result", id: m.id, error: "crash", message: String(err && err.message || err) });
  }
};
