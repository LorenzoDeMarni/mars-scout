// End-to-end check of the web app in headless Chrome, driven over the DevTools protocol (no extra packages).
// Usage: node tools/check.mjs [base-url] [out-dir]     (serve docs/ first, e.g. python3 -m http.server 8765 --directory docs)
// Loads the app at desktop and phone sizes, waits for real route planning, clicks and drags on the map like a
// user, checks the results, saves screenshots, and fails on any JavaScript error.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const BASE = process.argv[2] || "http://127.0.0.1:8765/";
const OUT = process.argv[3] || "check-out";
mkdirSync(OUT, { recursive: true });
const PORT = 9333;
const chrome = spawn("google-chrome", ["--headless=new", `--remote-debugging-port=${PORT}`, "--no-first-run",
  "--no-default-browser-check", `--user-data-dir=${mkdtempSync(join(tmpdir(), "chk-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let ws, seq = 0;
const pending = new Map(), listeners = [];
async function connect() {
  for (let k = 0; k < 50; k++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const page = list.find((t) => t.type === "page");
      if (page) { ws = new WebSocket(page.webSocketDebuggerUrl); break; }
    } catch { /* not up yet */ }
    await sleep(200);
  }
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  ws.addEventListener("message", (e) => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(m.error.message)) : res(m.result); }
    else listeners.forEach((f) => f(m));
  });
}
const send = (method, params = {}) => new Promise((res, rej) => { const id = ++seq; pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.value;
async function waitFor(expr, ms = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if (await evaluate(expr)) return true; await sleep(150); }
  throw new Error(`timed out waiting for: ${expr}`);
}
async function shot(name) {
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, `${name}.png`), Buffer.from(data, "base64"));
}
const errors = [];
const failures = [];
const check = (ok, msg) => { if (!ok) failures.push(msg); console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); };

async function open(width, height, mobile, hash = "") {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: mobile ? 2 : 1, mobile });
  await send("Page.navigate", { url: `${BASE}?test${hash}` });
  await waitFor("document.body && document.body.dataset.state === 'ready' || document.body.dataset.state === 'error'");
  check(await evaluate("document.body.dataset.state") === "ready", `${width}x${height}: app loaded`);
}
// the planned result for the current A/B (waits for the worker)
async function waitPlanned() {
  await waitFor("window.__app && __app.state.result && !document.querySelector('.card.busy')", 30000);
  await sleep(1100); // let the draw-in animation finish before screenshots
}
async function mapPixel(lat, lng) {
  return evaluate(`(() => { const p = __app.map.latLngToContainerPoint([${lat}, ${lng}]); const r = document.getElementById('map').getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; })()`);
}
async function click(x, y) {
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
    await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  }
}
async function drag(x0, y0, x1, y1) {
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0, y: y0 });
  await send("Input.dispatchMouseEvent", { type: "mousePressed", x: x0, y: y0, button: "left", clickCount: 1 });
  for (let k = 1; k <= 12; k++) {
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0 + (x1 - x0) * k / 12, y: y0 + (y1 - y0) * k / 12, button: "left", buttons: 1 });
    await sleep(16);
  }
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x1, y: y1, button: "left", clickCount: 1 });
}
const routesSummary = () => evaluate(`Object.fromEntries(Object.entries(__app.state.result.routes).map(([k, r]) => [k, { m: Math.round(r.stats.lengthM), max: +r.stats.maxSlope.toFixed(1), cells: r.path.length }]))`);

async function main() {
  await connect();
  await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable");
  listeners.push((m) => {
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error" && !/trek\.nasa\.gov/.test(m.params.entry.url || "")) errors.push(`${m.params.entry.text} ${m.params.entry.url || ""}`);
  });

  // 1. Desktop: opens on a real Curiosity drive with three routes and a recommendation
  await open(1440, 900, false);
  await waitPlanned();
  const r1 = await routesSummary();
  console.log("   opening drive:", JSON.stringify(r1));
  check(Object.keys(r1).length === 3, "three routes planned on load");
  check(r1.fastest.m <= r1.safest.m && r1.fastest.m <= r1.smoothest.m, "fastest is the shortest");
  check(r1.safest.max <= r1.fastest.max, "safest is no steeper than fastest");
  check(await evaluate("!!document.querySelector('.badge:not([hidden])')"), "a route is marked recommended");
  check(await evaluate("!document.getElementById('verdict').hidden && document.getElementById('verdict').textContent.length > 20"), "verdict sentence shown");
  check(await evaluate("!document.getElementById('compare').hidden"), "Curiosity comparison shown for the opening drive");
  check(await evaluate("/#a=.*&b=.*&drive=1/.test(location.hash)"), "shareable URL written");
  await shot("1-desktop-open");

  // 2. Select a different route via its card
  await evaluate("document.querySelector('.card[data-key=\"smoothest\"]').click()");
  check(await evaluate("document.querySelector('.card[data-key=\"smoothest\"]').getAttribute('aria-pressed') === 'true' && document.getElementById('profile-name').textContent === 'Smoothest'"), "card click selects the route and its profile");

  // 3. Click the map for a new destination (to the east of the drive)
  const m = await evaluate("__app.state.meta");
  // a visible spot on the map, right of the panel
  let [x, y] = [1060, 330];
  console.log("   clicking", Math.round(x), Math.round(y), "on", await evaluate(`(() => { const e = document.elementFromPoint(${x}, ${y}); return e.tagName + "." + (e.getAttribute("class") || ""); })()`));
  const bBefore = await evaluate("__app.state.b");
  await click(x, y);
  await sleep(300);
  check(bBefore !== await evaluate("__app.state.b"), "clicking the map sets a new destination");
  await waitPlanned();
  check(await evaluate("__app.state.preset === null && document.getElementById('compare').hidden"), "clicking the map leaves the real-drive comparison");
  const r2 = await routesSummary();
  console.log("   new destination:", JSON.stringify(r2));
  check(r2.fastest.m > 0, "re-planned after clicking a new destination");
  await shot("2-desktop-new-destination");

  // 4. Drag A somewhere else
  const [ax, ay] = await mapPixel(...(await evaluate("__app.cellToLatLng(__app.state.a)")));
  const before = await evaluate("__app.state.a");
  await drag(ax, ay, ax - 120, ay + 60);
  await waitFor(`__app.state.a !== ${before}`, 5000).catch(() => {});
  await waitPlanned();
  check(await evaluate(`__app.state.a !== ${before}`), "dragging A moves the start and re-plans");

  // 5. Click outside the mapped area
  const [ox, oy] = await mapPixel(m.north + 0.01, m.west - 0.01);
  if (ox > 450 && oy > 0 && ox < 1440 && oy < 900) {
    await click(ox, oy);
    await sleep(200);
    check(await evaluate("!document.getElementById('toast').hidden && /outside/.test(document.getElementById('toast').textContent)"), "click outside the map shows a message");
  }

  // 6. Blocked ground: find a blocked cell inside a big blocked area and send B there; expect a snap or a clear message
  const blockedCell = await evaluate(`(() => { const g = __app.state.grid; for (let y = 300; y < 700; y++) for (let x = 300; x < 700; x++) { const i = y * g.cols + x; let all = true; for (let d = -6; d <= 6 && all; d++) for (let e = -6; e <= 6; e++) if (!g.blocked[(y + d) * g.cols + x + e]) { all = false; break; } if (all) return i; } return -1; })()`);
  if (blockedCell >= 0) {
    const ll = await evaluate(`__app.cellToLatLng(${blockedCell})`);
    await evaluate(`void __app.map.setView([${ll[0]}, ${ll[1]}], 16, { animate: false })`);
    await sleep(300);
    [x, y] = await mapPixel(...ll);
    await click(x, y);
    await waitFor("!document.querySelector('.card.busy')");
    await sleep(300);
    const outcome = await evaluate("({ moved: !__app.state.grid.blocked[__app.state.b], hint: document.getElementById('hint').textContent, toast: document.getElementById('toast').hidden ? '' : document.getElementById('toast').textContent })");
    check(outcome.moved || /No drivable route|cut off/.test(outcome.hint), `click on blocked ground is handled (${outcome.moved ? "snapped" : "explained"})`);
    await shot("3-desktop-blocked-click");
  }

  // 7. Each real drive preset plans and compares
  const nPresets = await evaluate("document.querySelectorAll('.chip').length");
  for (let i = 0; i < nPresets; i++) {
    await evaluate(`document.querySelectorAll('.chip')[${i}].click()`);
    await waitFor(`__app.state.preset === ${i}`);
    await waitPlanned();
    check(await evaluate("!document.getElementById('compare').hidden"), `real drive ${i + 1} plans and compares`);
  }

  // 8. Rover's-eye view: open a camera stop from the map, step through how it sees, then close
  const stop = await evaluate("(() => { const v = __app.state.eye.views.find((x) => x.rocks.length >= 2) || __app.state.eye.views[0]; return [v.lat, v.lon, v.sol, v.rocks.length]; })()");
  const viewBefore = await evaluate("[__app.map.getZoom(), __app.state.a, __app.state.b]");
  await evaluate(`void __app.map.setView([${stop[0]}, ${stop[1]}], 17, { animate: false })`);
  await sleep(300);
  [x, y] = await mapPixel(stop[0], stop[1]);
  await click(x, y);
  await waitFor("!document.getElementById('eye').hidden", 5000).catch(() => {});
  check(await evaluate("!document.getElementById('eye').hidden"), "clicking a camera stop opens the rover's-eye view");
  check(await evaluate(`document.getElementById('eye-sol').textContent === 'Sol ${stop[2]}'`), "the right stop is shown");
  check(await evaluate("/^(Looks clear|Drive with care|Obstacle)/.test(document.getElementById('eye-verdict').textContent)"), "a plain verdict is shown");
  check(await evaluate(`__app.state.a === ${viewBefore[1]} && __app.state.b === ${viewBefore[2]}`), "opening a stop doesn't move A or B");
  for (const step of ["photo", "depth", "height", "hazards"]) {
    await evaluate(`document.querySelector('#eye .tabs [data-step="${step}"]').click()`);
    await waitFor("document.getElementById('eye-photo').complete && document.getElementById('eye-photo').naturalWidth > 0", 8000).catch(() => {});
    const ok = await evaluate(`document.querySelector('#eye .tabs [data-step="${step}"]').getAttribute('aria-selected') === 'true' && document.getElementById('eye-photo').naturalWidth > 0 && document.getElementById('eye-cap').textContent.length > 40`);
    check(ok, `step "${step}" shows its image and caption`);
    if (step === "photo") {
      await waitFor("document.getElementById('eye-right').naturalWidth > 0", 5000).catch(() => {});
      check(await evaluate("!document.getElementById('eye-inset').hidden && document.getElementById('eye-right').naturalWidth > 0"), "the right camera's photo shows as an inset");
    }
    if (step === "hazards") {
      check(await evaluate(`document.querySelectorAll('#eye-rocks polygon').length === ${stop[3]}`), "every measured rock is outlined");
      check(await evaluate("document.querySelectorAll('#eye-rocks text').length >= 1 && /\\d+ cm/.test(document.querySelector('#eye-rocks text').textContent)"), "rocks are labelled with their height");
      check(await evaluate("!document.getElementById('eye-overlay').hidden && document.getElementById('eye-overlay').naturalWidth > 0"), "slope colours are overlaid");
      await shot("4a-desktop-eye-hazards");
    }
  }
  check(await evaluate("document.querySelectorAll('#eye-list li').length >= 1"), "rocks are listed with height and distance");
  await evaluate("document.getElementById('eye-close').click()");
  await sleep(1000);
  check(await evaluate("document.getElementById('eye').hidden"), "rover's-eye view closes");

  // 9. How it works dialog
  await evaluate("document.getElementById('open-how').click()");
  check(await evaluate("document.getElementById('how').open && !/\\b(undefined|NaN)\\b/.test(document.getElementById('how').textContent)"), "How it works opens with real numbers filled in");
  await shot("4-desktop-how");
  await evaluate("document.getElementById('how').close()");

  // 10. Shared link restores the same route
  const hash = await evaluate("location.hash");
  const routesBefore = await routesSummary();
  await open(1440, 900, false, hash);
  await waitPlanned();
  check(JSON.stringify(await routesSummary()) === JSON.stringify(routesBefore), "a shared link reopens the same routes");

  // 11. Phone
  await open(390, 844, true);
  await waitPlanned();
  check(await evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "phone: no sideways scrolling");
  await shot("5-phone-top");
  await evaluate("window.scrollTo(0, 520)");
  await sleep(300);
  await shot("6-phone-panel");
  // phone: open a camera stop and check the panel fits
  const pstop = await evaluate("(() => { const v = __app.state.eye.views.find((x) => x.rocks.length >= 2) || __app.state.eye.views[0]; return [v.lat, v.lon]; })()");
  await evaluate("window.scrollTo(0, 0)");
  await evaluate(`void __app.map.setView([${pstop[0]}, ${pstop[1]}], 17, { animate: false })`);
  await sleep(400);
  [x, y] = await mapPixel(pstop[0], pstop[1]);
  await click(x, y);
  await waitFor("!document.getElementById('eye').hidden", 5000).catch(() => {});
  await sleep(1200);
  check(await evaluate("!document.getElementById('eye').hidden && document.getElementById('eye').getBoundingClientRect().width <= window.innerWidth"), "phone: rover's-eye view opens and fits the screen");
  check(await evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "phone: still no sideways scrolling with the panel open");
  await evaluate("document.getElementById('eye').scrollIntoView({ block: 'start' })");
  await sleep(300);
  await shot("7-phone-eye");

  check(errors.length === 0, `no JavaScript errors${errors.length ? ": " + errors.join(" | ") : ""}`);
  console.log(failures.length ? `\n${failures.length} check(s) failed` : "\nall checks passed");
  process.exitCode = failures.length ? 1 : 0;
}

main().catch((e) => { console.error(e); process.exitCode = 1; }).finally(() => { try { ws?.close(); } catch {} chrome.kill(); });
