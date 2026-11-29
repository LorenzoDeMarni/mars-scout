// Mars Rover Route Planner: map, pins, route cards, elevation chart and Curiosity comparisons.
// The heavy lifting (A* over a million cells) runs in worker.js; see planner.js for the algorithm.
import { PROFILES } from "./planner.js";

const $ = (id) => document.getElementById(id);
const ORDER = ["fastest", "safest", "smoothest"];
const COLORS = { fastest: "#60a5fa", safest: "#34d399", smoothest: "#c084fc" };
const NEAR_M = 20;
const MARS = L.extend({}, L.CRS.EPSG4326, { R: 3396190 }); // Mars radius, so the scale bar reads true

const state = {
  meta: null, presets: [], ready: false,
  a: null, b: null,           // cell indices
  result: null, selected: null, hover: null,
  preset: null, reqId: 0, worker: null,
};

// ---------- Map ----------------------------------------------------------------------------------------
const map = L.map("map", { crs: MARS, minZoom: 12, maxZoom: 20, zoomSnap: 0.25, zoomControl: false, attributionControl: false });
L.control.zoom({ position: "topright" }).addTo(map);
L.control.attribution({ position: "bottomright", prefix: '<a href="https://leafletjs.com">Leaflet</a>' }).addTo(map);
L.control.scale({ position: "bottomright", imperial: false, maxWidth: 120 }).addTo(map);
// Mars Trek tiles are plain lat/lon (equirectangular). CTX underneath, HiRISE (25 cm/pixel) on top where it exists.
L.tileLayer("https://trek.nasa.gov/tiles/Mars/EQ/Gale_CTX_BlockAdj_dd/1.0.0/default/default028mm/{z}/{y}/{x}.png",
  { maxNativeZoom: 12, maxZoom: 20, attribution: "NASA/JPL-Caltech/MSSS" }).addTo(map);
L.tileLayer("https://trek.nasa.gov/tiles/Mars/EQ/curiosity_hirise_mosaic/1.0.0/default/default028mm/{z}/{y}/{x}.png",
  { maxNativeZoom: 16, maxZoom: 20, attribution: 'UArizona · <a href="https://trek.nasa.gov/mars/">Mars Trek</a>' }).addTo(map);
map.setView([-4.8013, 137.3943], 13.5);

const pinIcon = (label, cls) => L.divIcon({ className: "", html: `<div class="pin ${cls}">${label}</div>`, iconSize: [30, 30], iconAnchor: [15, 15] });
const markers = {
  a: L.marker([0, 0], { icon: pinIcon("A", "a"), draggable: true, keyboard: false, zIndexOffset: 1000, title: "Start (drag to move)" }),
  b: L.marker([0, 0], { icon: pinIcon("B", "b"), draggable: true, keyboard: false, zIndexOffset: 1000, title: "Destination (drag to move)" }),
};
const probe = L.marker([0, 0], { icon: L.divIcon({ className: "", html: '<div class="probe"></div>', iconSize: [12, 12], iconAnchor: [6, 6] }), interactive: false, keyboard: false });
let hazardLayer = null, curiosityLayer = null, segmentLayer = null;
let routeLayers = {};

// ---------- Grid geometry ------------------------------------------------------------------------------
function cellToLatLng(i) {
  const m = state.meta, x = i % m.cols, y = Math.floor(i / m.cols);
  return [m.north - (y + 0.5) / m.rows * (m.north - m.south), m.west + (x + 0.5) / m.cols * (m.east - m.west)];
}
function latLngToXY({ lat, lng }) {
  const m = state.meta;
  return [(lng - m.west) / (m.east - m.west) * m.cols, (m.north - lat) / (m.north - m.south) * m.rows];
}
function latLngToCell(ll) {
  const [x, y] = latLngToXY(ll), m = state.meta;
  if (x < 0 || y < 0 || x >= m.cols || y >= m.rows) return -1;
  return Math.floor(y) * m.cols + Math.floor(x);
}

// ---------- Formatting ---------------------------------------------------------------------------------
const fmtDist = (m) => (m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${Math.round(m)} m`);
const fmtSols = (m) => {
  const sols = m / state.meta.checks.median_m_per_driving_sol;
  return sols < 1 ? "< 1 sol" : `≈ ${Math.round(sols)} sol${Math.round(sols) === 1 ? "" : "s"}`;
};
const deg = (v) => `${v.toFixed(v < 10 ? 1 : 0)}°`;

// ---------- Loading ------------------------------------------------------------------------------------
async function readPixels(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  // read the raw bytes: no colour management or premultiplying, or the encoded numbers would change
  const bmp = await createImageBitmap(await res.blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = bmp.width; canvas.height = bmp.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  return ctx.getImageData(0, 0, bmp.width, bmp.height).data;
}

async function load() {
  const [meta, presets, eye, terrain, elevPx] = await Promise.all([
    fetch("data/meta.json").then((r) => r.json()),
    fetch("data/presets.json").then((r) => r.json()),
    fetch("data/eye.json").then((r) => r.json()),
    readPixels("data/terrain.png"),
    readPixels("data/elev.png"),
  ]);
  state.meta = meta;
  state.presets = presets.presets;
  state.eye = eye;
  for (const [i, r, g, b] of meta.spot) {
    if (terrain[4 * i] !== r || terrain[4 * i + 1] !== g || terrain[4 * i + 2] !== b) {
      throw new Error("This browser changed the terrain image's colours while decoding it, so the data can't be trusted.");
    }
  }
  const n = meta.cols * meta.rows;
  const grid = {
    cols: meta.cols, rows: meta.rows, cellM: meta.cell_m,
    slope: new Float32Array(n), rough: new Float32Array(n), clearance: new Float32Array(n),
    elev: new Float32Array(n), blocked: new Uint8Array(n),
  };
  for (let i = 0; i < n; i++) {
    const r = terrain[4 * i];
    grid.blocked[i] = r === 255 ? 1 : 0;
    grid.slope[i] = r === 255 ? 0 : r / 4;
    grid.rough[i] = terrain[4 * i + 1] / 100;
    grid.clearance[i] = terrain[4 * i + 2];
    grid.elev[i] = meta.zmin + (elevPx[4 * i] * 256 + elevPx[4 * i + 1]) / 10;
  }
  state.grid = grid; // kept for the profile probe; the worker gets its own copy
  fillMeta(meta, eye);
  drawStaticLayers(meta);
  drawEyeStops(eye);
  buildCards();
  buildPresets();
  await startWorker(grid);
}

function startWorker(grid) {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    w.onerror = (e) => reject(new Error(e.message || "The planner failed to start."));
    w.onmessage = ({ data }) => {
      if (data.type === "ready") { state.worker = w; w.onmessage = onWorkerMessage; resolve(); }
    };
    const copy = { ...grid, slope: grid.slope.slice(), rough: grid.rough.slice(), clearance: grid.clearance.slice(), elev: grid.elev.slice(), blocked: grid.blocked.slice() };
    w.postMessage({ type: "init", grid: copy }, [copy.slope.buffer, copy.rough.buffer, copy.clearance.buffer, copy.elev.buffer, copy.blocked.buffer]);
  });
}

function fillMeta(meta, eye) {
  const c = meta.checks, sols = meta.curiosity.flat().map((w) => w.sol);
  const values = {
    limit: `${meta.limits.slope_deg}°`, waypoints: c.waypoints, near: c.within_one_cell_of_open,
    r: c.tilt_vs_slope_r.toFixed(2), mae: `${Math.round(c.tilt_vs_slope_mae_deg)}°`,
    rate: `${Math.round(c.median_m_per_driving_sol)} m`, "sol-first": Math.min(...sols), "sol-last": Math.max(...sols),
    stops: eye.views.length, rows: `${eye.checks.row_offset_px} px`,
    "eye-r": eye.checks.tilt_vs_orbit_r?.toFixed(2) ?? "–", "eye-n": eye.checks.tilt_vs_orbit_n,
    "eye-mae": `${Math.round(eye.checks.tilt_vs_orbit_mae_deg)}°`,
  };
  document.querySelectorAll("[data-meta]").forEach((el) => { el.textContent = values[el.dataset.meta] ?? el.textContent; });
}

function drawStaticLayers(meta) {
  const bounds = L.latLngBounds([meta.south, meta.west], [meta.north, meta.east]);
  map.setMaxBounds(bounds.pad(0.5));
  hazardLayer = L.imageOverlay("data/hazards.png", bounds, { opacity: 0.85, interactive: false, className: "hazards" }).addTo(map);
  curiosityLayer = L.layerGroup(meta.curiosity.map((run) => L.polyline(run.map((w) => [w.lat, w.lon]),
    { color: "#fff", weight: 2, opacity: 0.55, dashArray: "5 6", interactive: false }))).addTo(map);
  L.rectangle(bounds, { color: "#fff", weight: 1, opacity: 0.35, fill: false, dashArray: "2 6", interactive: false }).addTo(map);
}

// ---------- Planning -----------------------------------------------------------------------------------
function requestPlan() {
  if (state.a == null || state.b == null || !state.worker) return;
  const id = ++state.reqId;
  setHint('<span class="spinner" aria-hidden="true"></span>Planning three routes across a million cells…');
  document.querySelectorAll(".card").forEach((c) => c.classList.add("busy"));
  state.worker.postMessage({ type: "plan", id, a: state.a, b: state.b, caution: state.meta.limits.caution_deg });
}

function onWorkerMessage({ data }) {
  if (data.type !== "result" || data.id !== state.reqId) return; // a newer request superseded this one
  document.querySelectorAll(".card").forEach((c) => c.classList.remove("busy"));
  const moved = (data.a !== state.a) || (data.b !== state.b);
  state.a = data.a; state.b = data.b;
  placeMarkers();
  if (data.error) {
    clearRoutes();
    const msg = {
      unreachable: "No drivable route: <b>B</b> is cut off by steep ground or ledges. Try a spot in the open, unshaded ground.",
      "start-blocked": "<b>A</b> is on undrivable ground with nothing drivable nearby. Pick a spot in the open, unshaded ground.",
      same: "Start and destination are the same spot. Click somewhere else for <b>B</b>.",
      crash: "Something went wrong while planning. Try another pair of points.",
    }[data.error];
    setHint(msg, true);
    if (data.message) console.error(data.message);
    return;
  }
  if (moved) toast("Moved to the nearest drivable spot");
  state.result = data;
  state.selected = data.rec.key;
  drawRoutes(true);
  renderCards();
  renderVerdict();
  renderProfile();
  renderCompare();
  writeHash();
  setHint(`Planned in ${data.ms < 1000 ? `${Math.round(data.ms)} ms` : `${(data.ms / 1000).toFixed(1)} s`}. <b>Click the map</b> for a new destination, or drag <b>A</b> and <b>B</b>. <button type="button" class="link" data-act="reset">Start over</button>`);
}

// ---------- Map interaction ----------------------------------------------------------------------------
map.on("click", (e) => {
  if (!state.ready) return;
  const cell = latLngToCell(e.latlng);
  if (cell < 0) { toast("That's outside the mapped area. Pick a spot inside the dotted square."); return; }
  if (state.a == null) {
    state.a = cell;
    placeMarkers();
    setHint("Now click your <b>destination</b>.");
    return;
  }
  state.b = cell;
  leavePreset();
  placeMarkers();
  requestPlan();
});

for (const key of ["a", "b"]) {
  markers[key].on("dragend", () => {
    const cell = latLngToCell(markers[key].getLatLng());
    if (cell < 0) { toast("That's outside the mapped area."); placeMarkers(); return; }
    state[key] = cell;
    leavePreset();
    requestPlan();
  });
}

function placeMarkers() {
  for (const key of ["a", "b"]) {
    if (state[key] == null) { markers[key].remove(); continue; }
    markers[key].setLatLng(cellToLatLng(state[key]));
    if (!map.hasLayer(markers[key])) markers[key].addTo(map);
  }
}

function startOver() {
  state.a = state.b = null; state.result = null;
  leavePreset();
  clearRoutes();
  placeMarkers();
  history.replaceState(null, "", location.pathname);
  setHint("<b>Click the map</b> to set a start.");
}

// ---------- Routes on the map --------------------------------------------------------------------------
function chaikin(pts, rounds = 2) {
  // corner-cutting for a smoother line on screen; stats always use the real cells
  let p = pts;
  for (let r = 0; r < rounds; r++) {
    if (p.length < 3) return p;
    const out = [p[0]];
    for (let k = 0; k < p.length - 1; k++) {
      const [a0, a1] = p[k], [b0, b1] = p[k + 1];
      out.push([0.75 * a0 + 0.25 * b0, 0.75 * a1 + 0.25 * b1], [0.25 * a0 + 0.75 * b0, 0.25 * a1 + 0.75 * b1]);
    }
    out.push(p[p.length - 1]);
    p = out;
  }
  return p;
}

function clearRoutes() {
  Object.values(routeLayers).forEach(({ halo, line }) => { halo.remove(); line.remove(); });
  routeLayers = {};
  state.result = null;
  probe.remove();
  $("verdict").hidden = true;
  $("profile-block").hidden = true;
  renderCards();
  renderCompare();
}

function drawRoutes(animate) {
  Object.values(routeLayers).forEach(({ halo, line }) => { halo.remove(); line.remove(); });
  routeLayers = {};
  const order = [...ORDER].sort((p, q) => (p === state.selected) - (q === state.selected)); // selected on top
  for (const key of order) {
    const pts = chaikin(Array.from(state.result.routes[key].path, cellToLatLng));
    const sel = key === state.selected;
    const halo = L.polyline(pts, { color: "#000", weight: sel ? 10 : 7, opacity: sel ? 0.55 : 0.35, lineCap: "round", lineJoin: "round", interactive: false }).addTo(map);
    const line = L.polyline(pts, { color: COLORS[key], weight: sel ? 5.5 : 3.5, opacity: sel ? 1 : 0.8, lineCap: "round", lineJoin: "round", bubblingMouseEvents: false, className: "route-path" }).addTo(map);
    line.on("click", () => select(key));
    line.on("mouseover", () => hover(key));
    line.on("mouseout", () => hover(null));
    routeLayers[key] = { halo, line };
    if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) drawIn(line._path), drawIn(halo._path);
  }
}

function drawIn(path) {
  if (!path || !path.getTotalLength) return;
  const len = path.getTotalLength();
  path.style.transition = "none";
  path.style.strokeDasharray = `${len} ${len}`;
  path.style.strokeDashoffset = `${len}`;
  path.getBoundingClientRect(); // apply the start state before animating
  path.style.transition = "stroke-dashoffset 0.9s cubic-bezier(0.3, 0.7, 0.2, 1)";
  path.style.strokeDashoffset = "0";
  // drop the dash once drawn, so zooming (which redraws the path) can't leave it half-dashed
  setTimeout(() => { path.style.transition = ""; path.style.strokeDasharray = ""; path.style.strokeDashoffset = ""; }, 1000);
}

function styleRoutes() {
  const focus = state.hover || state.selected;
  for (const [key, { halo, line }] of Object.entries(routeLayers)) {
    const on = key === focus;
    line.setStyle({ weight: on ? 5.5 : 3.5, opacity: on ? 1 : (state.hover ? 0.45 : 0.8) });
    halo.setStyle({ weight: on ? 10 : 7, opacity: on ? 0.55 : 0.3 });
    if (on) { halo.bringToFront(); line.bringToFront(); }
  }
}

function select(key) {
  if (!state.result || !state.result.routes[key]) return;
  state.selected = key;
  styleRoutes();
  renderCards();
  renderProfile();
}
function hover(key) { state.hover = key; styleRoutes(); }

// ---------- Panel ----------------------------------------------------------------------------------------
function buildCards() {
  $("routes").innerHTML = ORDER.map((key) => `
    <button type="button" class="card none" data-key="${key}" style="--c:${COLORS[key]}" aria-pressed="false">
      <div class="card-top"><span class="card-name">${PROFILES[key].label}</span><span class="badge" hidden>Recommended</span></div>
      <div class="card-blurb">${PROFILES[key].blurb}</div>
      <div class="metrics">
        <div class="metric"><b data-f="dist">–</b><span>distance</span></div>
        <div class="metric" data-m="tilt"><b data-f="tilt">–</b><span>max tilt</span></div>
        <div class="metric"><b data-f="time">–</b><span title="At Curiosity's median pace in this area">driving</span></div>
      </div>
    </button>`).join("");
  document.querySelectorAll(".card").forEach((card) => {
    card.addEventListener("click", () => select(card.dataset.key));
    card.addEventListener("mouseenter", () => state.result && hover(card.dataset.key));
    card.addEventListener("mouseleave", () => state.result && hover(null));
  });
}

function renderCards() {
  const caution = state.meta.limits.caution_deg;
  document.querySelectorAll(".card").forEach((card) => {
    const key = card.dataset.key;
    const s = state.result && state.result.routes[key].stats;
    card.classList.toggle("none", !s);
    card.setAttribute("aria-pressed", String(!!s && key === state.selected));
    card.querySelector(".badge").hidden = !s || state.result.rec.key !== key;
    card.querySelector('[data-f="dist"]').textContent = s ? fmtDist(s.lengthM) : "–";
    card.querySelector('[data-f="tilt"]').textContent = s ? deg(s.maxSlope) : "–";
    card.querySelector('[data-f="time"]').textContent = s ? fmtSols(s.lengthM) : "–";
    card.querySelector('[data-m="tilt"]').classList.toggle("warn", !!s && s.maxSlope > caution);
  });
}

function renderVerdict() {
  const { rec } = state.result;
  const el = $("verdict");
  el.innerHTML = `<b>Take ${PROFILES[rec.key].label}.</b> ${rec.sentence}`;
  el.hidden = false;
}

// ---------- Elevation profile ----------------------------------------------------------------------------
const canvas = $("profile");
let profileGeom = null;

function renderProfile() {
  const block = $("profile-block");
  if (!state.result) { block.hidden = true; return; }
  block.hidden = false;
  const key = state.selected;
  const prof = state.result.routes[key].stats.profile;
  $("profile-name").textContent = PROFILES[key].label;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 50, r: 8, t: 8, b: 30 };
  const total = prof.at(-1).d || 1;
  const base = prof[0].elev; // heights are shown relative to the start (Mars elevations here are about -3,600 m)
  let lo = Infinity, hi = -Infinity;
  for (const p of prof) { lo = Math.min(lo, p.elev); hi = Math.max(hi, p.elev); }
  if (hi - lo < 10) { const mid = (hi + lo) / 2; lo = mid - 5; hi = mid + 5; }
  const x = (d) => pad.l + d / total * (W - pad.l - pad.r);
  const yTop = pad.t, yBot = H - pad.b;
  const y = (e) => yBot - (e - lo) / (hi - lo) * (yBot - yTop);
  // elevation area
  const grad = ctx.createLinearGradient(0, yTop, 0, yBot);
  grad.addColorStop(0, `${COLORS[key]}55`); grad.addColorStop(1, `${COLORS[key]}05`);
  ctx.beginPath();
  ctx.moveTo(x(0), yBot);
  prof.forEach((p) => ctx.lineTo(x(p.d), y(p.elev)));
  ctx.lineTo(x(total), yBot);
  ctx.closePath();
  ctx.fillStyle = grad; ctx.fill();
  ctx.beginPath();
  prof.forEach((p, k) => (k ? ctx.lineTo(x(p.d), y(p.elev)) : ctx.moveTo(x(p.d), y(p.elev))));
  ctx.strokeStyle = COLORS[key]; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
  // tilt strip
  const caution = state.meta.limits.caution_deg;
  for (let k = 1; k < prof.length; k++) {
    ctx.fillStyle = prof[k].slope > caution ? "#f5a623" : "#34d399";
    ctx.fillRect(x(prof[k - 1].d), yBot + 4, Math.max(1, x(prof[k].d) - x(prof[k - 1].d)), 6);
  }
  // labels
  ctx.fillStyle = "#74747c"; ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const rel = (e) => { const v = Math.round(e - base); return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v)} m`; };
  ctx.fillText(rel(hi), pad.l - 6, yTop + 4);
  ctx.fillText(rel(lo), pad.l - 6, yBot - 4);
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  ctx.fillText("0", pad.l, H - 4);
  ctx.textAlign = "right";
  ctx.fillText(fmtDist(total), W - pad.r, H - 4);
  profileGeom = { prof, x, y, total, pad, W, rel };
}

function profileAt(clientX) {
  if (!profileGeom) return null;
  const r = canvas.getBoundingClientRect();
  const { prof, pad, W, total } = profileGeom;
  const d = Math.max(0, Math.min(1, (clientX - r.left - pad.l) / (W - pad.l - pad.r))) * total;
  let lo = 0, hi = prof.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (prof[mid].d < d) lo = mid + 1; else hi = mid; }
  return lo;
}

function showProbe(clientX) {
  const k = profileAt(clientX);
  if (k == null || !state.result) return;
  const p = profileGeom.prof[k];
  const cell = state.result.routes[state.selected].path[k];
  probe.setLatLng(cellToLatLng(cell));
  if (!map.hasLayer(probe)) probe.addTo(map);
  const tip = $("profile-tip");
  tip.textContent = `${fmtDist(p.d)} in · ${profileGeom.rel(p.elev)} · ${deg(p.slope)} tilt`;
  tip.hidden = false;
  const px = profileGeom.x(p.d);
  tip.style.left = `${Math.max(70, Math.min(px, canvas.clientWidth - 70))}px`;
  tip.style.top = "-26px";
}
function hideProbe() { probe.remove(); $("profile-tip").hidden = true; }
canvas.addEventListener("pointermove", (e) => showProbe(e.clientX));
canvas.addEventListener("pointerdown", (e) => showProbe(e.clientX));
canvas.addEventListener("pointerleave", hideProbe);
window.addEventListener("resize", () => state.result && renderProfile());

// ---------- Real Curiosity drives ------------------------------------------------------------------------
function buildPresets() {
  $("presets").innerHTML = state.presets.map((p, i) =>
    `<button type="button" class="chip" data-i="${i}" aria-pressed="false">${p.label}</button>`).join("");
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => usePreset(+chip.dataset.i, true)));
}

function usePreset(i, fly) {
  const p = state.presets[i];
  if (!p) return;
  state.preset = i;
  state.a = latLngToCell({ lat: p.a[0], lng: p.a[1] });
  state.b = latLngToCell({ lat: p.b[0], lng: p.b[1] });
  document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", String(+c.dataset.i === i)));
  const seg = curiositySegment(p);
  if (segmentLayer) segmentLayer.remove();
  segmentLayer = L.polyline(seg.map((w) => [w.lat, w.lon]), { color: "#fff", weight: 3.5, opacity: 0.95, dashArray: "7 7", interactive: false });
  if ($("show-curiosity").checked) segmentLayer.addTo(map);
  placeMarkers();
  const bounds = L.latLngBounds(seg.map((w) => [w.lat, w.lon])).extend(cellToLatLng(state.a)).extend(cellToLatLng(state.b));
  const padding = matchMedia("(max-width: 900px)").matches ? [30, 30] : [60, 60];
  const opts = { paddingTopLeft: matchMedia("(max-width: 900px)").matches ? padding : [440, 60], paddingBottomRight: padding };
  if (fly) map.flyToBounds(bounds, { ...opts, duration: 0.8 }); else map.fitBounds(bounds, opts);
  requestPlan();
}

function leavePreset() {
  if (state.preset == null) return;
  state.preset = null;
  if (segmentLayer) { segmentLayer.remove(); segmentLayer = null; }
  document.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", "false"));
  renderCompare();
}

function curiositySegment(p) {
  return state.meta.curiosity.flat().slice(p.from, p.to + 1);
}

/** Share of a route's length within NEAR_M metres of Curiosity's path (same measure as planner/presets.mjs). */
function shareNear(path, seg) {
  const cols = state.meta.cols, cellM = state.meta.cell_m;
  const pts = seg.map((w) => latLngToXY({ lat: w.lat, lng: w.lon }));
  const dist = (px, py) => {
    let best = Infinity;
    for (let k = 1; k < pts.length; k++) {
      const [ax, ay] = pts[k - 1], [bx, by] = pts[k];
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
      best = Math.min(best, Math.hypot(px - ax - t * dx, py - ay - t * dy));
    }
    return best * cellM;
  };
  let near = 0, total = 0;
  for (let k = 1; k < path.length; k++) {
    const a = path[k - 1], b = path[k];
    const ax = a % cols + 0.5, ay = Math.floor(a / cols) + 0.5, bx = b % cols + 0.5, by = Math.floor(b / cols) + 0.5;
    const len = Math.hypot(bx - ax, by - ay) * cellM;
    total += len;
    if (dist((ax + bx) / 2, (ay + by) / 2) <= NEAR_M) near += len;
  }
  return near / (total || 1);
}

function renderCompare() {
  const el = $("compare");
  if (state.preset == null || !state.result) { el.hidden = true; return; }
  const p = state.presets[state.preset];
  const seg = curiositySegment(p);
  const shares = ORDER.map((key) => [key, shareNear(state.result.routes[key].path, seg)]).sort((x, y) => y[1] - x[1]);
  const [bestKey, best] = shares[0];
  el.innerHTML = `Curiosity drove <b>${fmtDist(p.curiosityM)}</b> here between sols ${p.solFrom} and ${p.solTo}, tilting up to <b>${deg(p.curiosityMaxTilt)}</b>. `
    + `It detoured for science stops, so it took longer than any of these routes. <b style="color:${COLORS[bestKey]}">${PROFILES[bestKey].label}</b> follows its track most closely: <b>${Math.round(best * 100)}%</b> of the way within ${NEAR_M} m.`;
  el.hidden = false;
}

// ---------- Rover's-eye view: Curiosity's stereo cameras, measured in 3D -----------------------------------------
let eyeLayer = null, eyeFov = null, eyeRockDots = null, activeEyeDot = null, eyeView = null, eyeStep = "hazards";
let viewBeforeEye = null;
const DIRECTION = { ahead: "toward its next stop", right: "to the right of its route", behind: "back along its route", left: "to the left of its route" };
const VERDICT = { clear: "Looks clear", care: "Drive with care", blocked: "Obstacle" };
const STEP_CAPTION = {
  photo: () => `Curiosity's left navigation camera on sol ${eyeView.photo_sol}, looking ${DIRECTION[eyeView.direction]}. Its right camera, 42 cm away, took the same view at the same instant (inset).`,
  depth: () => "Every pixel is matched between the two photos: the further it shifts, the closer it is. <span class=\"k\" style=\"background:#e8453c\"></span>near <span class=\"k\" style=\"background:#3d6fe0\"></span>far. Black means no match: sky, the rover itself, or ground only one camera can see.",
  height: () => "The 3D points are levelled with the rover's tilt sensor and compared with the ground under them. Anything standing up glows: the brighter, the taller (up to 50 cm).",
  hazards: () => `Rocks taller than ${Math.round(state.eye.limits.rock_min_m * 100)} cm are outlined with their measured height. Ground is coloured by slope: <span class="k" style="background:#34d399"></span>under 15° <span class="k" style="background:#f5a623"></span>15–25° <span class="k" style="background:#e83c3c"></span>steeper.`,
};

function drawEyeStops(eye) {
  eyeLayer = L.layerGroup(eye.views.map((v) => {
    const dot = L.circleMarker([v.lat, v.lon], { radius: 5, color: "#000", weight: 2, fillColor: "#fff", fillOpacity: 1, bubblingMouseEvents: false });
    dot.bindTooltip(`Sol ${v.sol} · rover's-eye view`, { direction: "top", offset: [0, -6] });
    dot.on("click", () => openEye(v, dot));
    return dot;
  })).addTo(map);
}

function fovWedge(v, metres = state.eye.limits.range_m) {
  const [lat, lon] = v.camera;
  const pts = [[lat, lon]];
  for (let a = -22.5; a <= 22.5; a += 3.75) {
    const az = (v.compass + a) * Math.PI / 180;
    pts.push([lat + (metres * Math.cos(az)) / 3396190 * 180 / Math.PI,
              lon + (metres * Math.sin(az)) / (3396190 * Math.cos(lat * Math.PI / 180)) * 180 / Math.PI]);
  }
  return pts;
}

function openEye(v, dot) {
  if (!eyeView) viewBeforeEye = { center: map.getCenter(), zoom: map.getZoom() };
  if (activeEyeDot) activeEyeDot.setStyle({ fillColor: "#fff", radius: 5 });
  activeEyeDot = dot;
  dot.setStyle({ fillColor: "#e8743b", radius: 7 });
  eyeView = v;
  // map: where the camera is looking, and the rocks it found
  eyeFov?.remove(); eyeRockDots?.remove();
  eyeFov = L.polygon(fovWedge(v), { color: "#fff", weight: 1.5, fillColor: "#fff", fillOpacity: 0.18, interactive: false }).addTo(map);
  eyeRockDots = L.layerGroup(v.rocks.map((r, i) => L.circleMarker(r.latlon, { radius: 3.5, weight: 1.5, color: "#000",
    fillColor: r.hazard ? "#e83c3c" : "#f5a623", fillOpacity: 1, interactive: false, className: `rockdot-${i}` }))).addTo(map);
  const offset = matchMedia("(max-width: 900px)").matches ? [0, 0] : [-210, 0];
  const target = map.project(v.camera, 19).subtract(offset);
  map.flyTo(map.unproject(target, 19), 19, { duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 0.8 });

  $("eye-sol").textContent = `Sol ${v.sol}`;
  const pill = `<span class="pill ${v.verdict.level}">${VERDICT[v.verdict.level]}</span>`;
  $("eye-verdict").innerHTML = `${pill}${v.verdict.level === "blocked" ? v.verdict.head.replace(/^Obstacle: /, "").replace(/^./, (c) => c.toUpperCase()) + " " : ""}${v.verdict.detail}`;
  $("eye-right").src = `data/eye/${v.id}_right.jpg`;
  $("eye-links").innerHTML = `Original NASA photos: <a href="${v.left_url}" target="_blank" rel="noopener">left</a> · <a href="${v.right_url}" target="_blank" rel="noopener">right</a>`;
  $("eye-list").innerHTML = v.rocks.slice(0, 5).map((r, i) =>
    `<li data-i="${i}" class="${r.hazard ? "hazard" : ""}"><i></i><span><b>${Math.round(r.height * 100)} cm</b> tall · ${r.distance.toFixed(1)} m away</span></li>`).join("");
  setEyeStep(eyeStep);
  $("eye").hidden = false;
  $("eye").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
}

function setEyeStep(step) {
  eyeStep = step;
  const v = eyeView;
  document.querySelectorAll("#eye .tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.step === step)));
  $("eye-photo").src = `data/eye/${v.id}${{ photo: "", depth: "_depth", height: "_height", hazards: "" }[step]}.jpg`;
  $("eye-photo").alt = { photo: `Curiosity's left navigation camera on sol ${v.photo_sol}`, depth: "Depth map from the stereo pair",
    height: "Height above the ground", hazards: "Rocks and slopes found in the photo" }[step];
  $("eye-inset").hidden = step !== "photo";
  $("eye-overlay").hidden = step !== "hazards";
  if (step === "hazards") $("eye-overlay").src = `data/eye/${v.id}_ground.png`;
  drawRockOutlines(step === "hazards" ? v.rocks : []);
  $("eye-cap").innerHTML = STEP_CAPTION[step]();
}

function drawRockOutlines(rocks) {
  const svg = $("eye-rocks");
  const labelled = new Set(rocks.slice(0, 6).map((_, i) => i)); // label the tallest few; outline all
  svg.innerHTML = rocks.map((r, i) => {
    const pts = r.outline.map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 1000).toFixed(1)}`).join(" ");
    const top = r.outline.reduce((m, p) => (p[1] < m[1] ? p : m), r.outline[0]);
    const label = labelled.has(i) ? `<text x="${(top[0] * 1000).toFixed(0)}" y="${Math.max(30, top[1] * 1000 - 10).toFixed(0)}" text-anchor="middle">${Math.round(r.height * 100)} cm</text>` : "";
    return `<polygon data-i="${i}" class="${r.hazard ? "hazard" : ""}" points="${pts}"></polygon>${label}`;
  }).join("");
}

function highlightRock(i, on) {
  document.querySelector(`#eye-rocks polygon[data-i="${i}"]`)?.classList.toggle("hot", on);
  eyeRockDots?.eachLayer((m) => { if (m.options.className === `rockdot-${i}`) m.setStyle({ radius: on ? 7 : 3.5 }); });
}
$("eye-list").addEventListener("mouseover", (e) => { const li = e.target.closest("li"); if (li) highlightRock(li.dataset.i, true); });
$("eye-list").addEventListener("mouseout", (e) => { const li = e.target.closest("li"); if (li) highlightRock(li.dataset.i, false); });
document.querySelectorAll("#eye .tabs button").forEach((b) => b.addEventListener("click", () => setEyeStep(b.dataset.step)));
document.querySelector("#eye .tabs").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const steps = ["photo", "depth", "height", "hazards"];
  const next = steps[(steps.indexOf(eyeStep) + (e.key === "ArrowRight" ? 1 : 3)) % 4];
  setEyeStep(next);
  document.querySelector(`#eye .tabs [data-step="${next}"]`).focus();
});

function closeEye() {
  if (!eyeView) return;
  $("eye").hidden = true;
  eyeFov?.remove(); eyeRockDots?.remove(); eyeFov = eyeRockDots = null;
  if (activeEyeDot) { activeEyeDot.setStyle({ fillColor: "#fff", radius: 5 }); activeEyeDot = null; }
  eyeView = null;
  if (viewBeforeEye) map.flyTo(viewBeforeEye.center, viewBeforeEye.zoom, { duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 0.8 });
  viewBeforeEye = null;
}
$("eye-close").addEventListener("click", closeEye);

// ---------- Layers ---------------------------------------------------------------------------------------
$("show-hazards").addEventListener("change", (e) => (e.target.checked ? hazardLayer.addTo(map) : hazardLayer.remove()));
$("show-curiosity").addEventListener("change", (e) => {
  const on = e.target.checked;
  for (const layer of [curiosityLayer, segmentLayer, eyeLayer]) if (layer) (on ? layer.addTo(map) : layer.remove());
  if (!on) closeEye();
});

// ---------- Hint, toast, dialog, URL ----------------------------------------------------------------------
function setHint(html, error = false) {
  const el = $("hint");
  el.innerHTML = html;
  el.classList.toggle("error", error);
}
$("hint").addEventListener("click", (e) => { if (e.target.closest('[data-act="reset"]')) startOver(); });

let toastTimer;
function toast(msg) {
  const el = $("toast");
  el.textContent = msg; el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 2600);
}

$("open-how").addEventListener("click", () => $("how").showModal());
$("how").addEventListener("click", (e) => { if (e.target === $("how")) $("how").close(); }); // click outside closes

function writeHash() {
  const f = (i) => cellToLatLng(i).map((v) => v.toFixed(6)).join(",");
  const parts = [`a=${f(state.a)}`, `b=${f(state.b)}`];
  if (state.preset != null) parts.push(`drive=${state.preset + 1}`);
  history.replaceState(null, "", `#${parts.join("&")}`);
}
function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  const pt = (s) => { const v = (s || "").split(",").map(Number); return v.length === 2 && v.every(Number.isFinite) ? { lat: v[0], lng: v[1] } : null; };
  return { a: pt(q.get("a")), b: pt(q.get("b")), drive: q.has("drive") ? +q.get("drive") - 1 : null };
}

// ---------- Start ------------------------------------------------------------------------------------------
// test hook for tools/check.mjs (only with ?test in the URL)
if (new URLSearchParams(location.search).has("test")) window.__app = { state, map, cellToLatLng, latLngToCell };

load().then(() => {
  state.ready = true;
  document.body.dataset.state = "ready";
  const h = readHash();
  if (h.drive != null && state.presets[h.drive]) { usePreset(h.drive, false); return; }
  const a = h.a && latLngToCell(h.a), b = h.b && latLngToCell(h.b);
  if (a >= 0 && b >= 0 && a != null && b != null) {
    state.a = a; state.b = b; placeMarkers();
    map.fitBounds(L.latLngBounds([cellToLatLng(a), cellToLatLng(b)]), { padding: [80, 80], paddingTopLeft: matchMedia("(max-width: 900px)").matches ? [40, 40] : [460, 80] });
    requestPlan();
    return;
  }
  usePreset(0, false);
}).catch((err) => {
  console.error(err);
  document.body.dataset.state = "error";
  setHint(`Couldn't load the terrain data. ${err.message || ""} Refresh the page to try again.`, true);
});
