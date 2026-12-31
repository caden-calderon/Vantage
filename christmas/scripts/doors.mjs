// Walks out of the front door of every house and names each frame that comes late, with what the page was doing in it.
// usage: ONLY=blue,party TURN=7 node scripts/doors.mjs   (needs the dev server; seconds for each house)
// Drawn off screen and muted: the picture never reaches the browser's own window, which loses the NVIDIA card here.
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const [, , query = '', secs = '16', keys = 'KeyV,KeyV,KeyM,Digit2,Digit1,KeyV'] = process.argv;
const profile = mkdtempSync(join(tmpdir(), 'vsmoke-')), port = 9850 + Math.floor(Math.random() * 100);
const chrome = spawn('nvidia-offload', ['google-chrome-stable', '--headless=new', '--mute-audio', '--autoplay-policy=no-user-gesture-required', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--enable-gpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--window-size=1680,945', 'about:blank'], { stdio: 'ignore', detached: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms)); const end = () => { try { process.kill(-chrome.pid); } catch {} }; process.on('exit', end);
let page; for (let i = 0; i < 60 && !page; i++) { await sleep(200); page = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((x) => x.type === 'page')).catch(() => undefined); }
const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
let id = 0; const wait = new Map(), log = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) { wait.get(d.id)?.(d); wait.delete(d.id); } if (d.method === 'Runtime.exceptionThrown') log.push(d.params.exceptionDetails.exception?.description); if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(d.params.type)) log.push(d.params.args.map((a) => a.value ?? a.description).join(' ')); };
const send = (method, params = {}) => new Promise((r) => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const read = async (e) => (await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true, userGesture: true })).result?.result?.value;
await send('Runtime.enable'); await send('Page.enable'); await send('Page.addScriptToEvaluateOnNewDocument', { source: `{ const P = GPUCanvasContext.prototype; let c, t; P.configure = function (d) { c = d; t = null; }; P.getConfiguration = () => c; P.unconfigure = () => {};
  P.getCurrentTexture = function () { const w = this.canvas.width, h = this.canvas.height; if (!t || t.width !== w || t.height !== h) t = c.device.createTexture({ size: [w, h], format: c.format, usage: 0x17 }); return t; }; }` });
await send('Emulation.setDeviceMetricsOverride', { width: 1680, height: 945, deviceScaleFactor: 1, mobile: false }); await send('Page.navigate', { url: `${process.env.VANTAGE_URL ?? 'http://localhost:5230/'}?probe&${query}` });
const t0 = Date.now(), up = () => ((Date.now() - t0) / 1000).toFixed(1);
for (let i = 0; i < 180; i++) { await sleep(500); const said = await read(`document.getElementById('fail')?.textContent`); if (said) { console.log('FAILED:', said, log.slice(0, 4).join(' | ')); process.exit(3); } if (await read(`!!document.querySelector('canvas') && window.vantage?.frame > 2`)) break; }
console.log(`there after ${up()} s`);
void (async () => { while (!(await read('window.vantage?.furnished'))) await sleep(200); console.log(`furnished after ${up()} s`); })();

while (!(await read('window.vantage?.furnished && !!window.probe'))) await sleep(200);
await sleep(Number(process.env.REST ?? 4000));
await read(`document.querySelector('canvas').click()`);
const { lots } = JSON.parse(readFileSync(new URL('../plan/plan.json', import.meta.url))), floors = { ladder: 0.35, grandmother: 0.35, blue: 0.45, couple: 0.52, dark: 0.42, engineer: 0.45, candles: 0.75, party: 0.35 };
await read(`(() => {
  const { scene, sound } = probe, T = window.T = [], cost = window.cost = {}, wrap = (o, k, name) => { const f = o[k]; if (typeof f !== 'function') return; o[k] = function (...a) { const t = performance.now(); try { return f.apply(this, a); } finally { cost[name] = (cost[name] ?? 0) + performance.now() - t; } }; };
  wrap(scene, 'render', 'render'); wrap(sound, 'update', 'sound'); wrap(sound, 'deed', 'deed'); wrap(scene.solids, 'follow', 'solids'); wrap(scene.trees, 'follow', 'trees'); wrap(scene.land, 'follow', 'land'); wrap(scene.pipeline, 'render', 'draw'); wrap(scene.deeds, 'update', 'deeds'); wrap(scene.prints, 'follow', 'prints'); wrap(scene.moving, 'follow', 'moving'); wrap(scene.bulbs, 'follow', 'bulbs'); wrap(scene.optics, 'expose', 'expose'); wrap(scene, 'reflect', 'reflect');
  let l = performance.now(), shown = 0; (function f(n) { const now = scene.solids.things.reduce((a, o) => a + (o.mesh.visible ? 1 : 0), 0); T.push([window.leg, n - (window.began ?? n), n - l, scene.inside, now - shown, { ...cost }]); shown = now; for (const k in cost) cost[k] = 0; l = n; requestAnimationFrame(f); })(l);
})()`);
const turn = Number(process.env.TURN ?? 7), only = process.env.ONLY?.split(','), press = (t, c) => read(`document.dispatchEvent(new KeyboardEvent('${t}', { code: '${c}', bubbles: true }))`);
for (const name of Object.keys(floors)) { if (only && !only.includes(name)) continue;
  const l = lots.find((o) => o.name === name), c = Math.cos(l.yaw), s = Math.sin(l.yaw), at = (x, z) => [l.x + x * c + z * s, l.z - x * s + z * c], [x, z] = at(0.1, -2.2);
  await read(`probe.walker.place(${x}, ${z}, ${l.yaw + Math.PI}, -0.05, ${l.y + floors[name]}); window.leg = '${name}'; window.began = performance.now()`); await sleep(1500);
  await press('keydown', 'KeyW'); await sleep(turn * 1000 - 1500); await press('keyup', 'KeyW'); }
const T = await read('JSON.stringify(T.filter((t) => t[0]))').then(JSON.parse);
for (const name of [...new Set(T.map((t) => t[0]))]) { const mine = T.filter((t) => t[0] === name && t[1] > 400), g = mine.map((t) => t[2]).sort((a, b) => a - b);
  console.log(`${name}: ${mine.length} frames, p95 ${g[Math.floor(g.length * 0.95)].toFixed(0)}, worst ${g.slice(-3).map((v) => v.toFixed(0)).join(' ')}`);
  for (const [, t, gap, inside, more, cost] of mine.filter((v) => v[2] > 25)) console.log(`   +${(t / 1000).toFixed(2)} s  ${gap.toFixed(0)} ms  inside ${inside.toFixed(2)}  meshes ${more > 0 ? '+' : ''}${more}  ${Object.entries(cost).filter(([, v]) => v > 1.5).sort((a, b) => b[1] - a[1]).map(([k, v]) => k + ' ' + v.toFixed(0)).join(', ')}`); }
// Headless pages cannot take the pointer.
const bad = [...new Set(log)].filter((l) => !/pointer lock/.test(l));
console.log(bad.length ? bad.slice(0, 6).join('\n') : 'no errors'); end(); await sleep(300); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(bad.length ? 1 : 0);
