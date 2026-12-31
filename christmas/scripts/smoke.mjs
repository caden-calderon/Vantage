// Opens the page as a visitor would, without ?test, presses every key while walking, and reports errors and frame times.
// Drawn off screen and muted: the picture never reaches the browser's own window, which loses the NVIDIA card here.
// usage: node scripts/smoke.mjs [QUERY] [SECONDS] [KEYS]
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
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
await send('Emulation.setDeviceMetricsOverride', { width: 1680, height: 945, deviceScaleFactor: 1, mobile: false }); await send('Page.navigate', { url: `${process.env.VANTAGE_URL ?? 'http://localhost:5230/'}?${query}` });
const t0 = Date.now(), up = () => ((Date.now() - t0) / 1000).toFixed(1);
for (let i = 0; i < 180; i++) { await sleep(500); const said = await read(`document.getElementById('fail')?.textContent`); if (said) { console.log('FAILED:', said, log.slice(0, 4).join(' | ')); process.exit(3); } if (await read(`!!document.querySelector('canvas') && window.vantage?.frame > 2`)) break; }
console.log(`there after ${up()} s`);
void (async () => { while (!(await read('window.vantage?.furnished'))) await sleep(200); console.log(`furnished after ${up()} s`); })();
await read(`document.querySelector('canvas').click(); window.T = []; let l = performance.now(); window.late = []; window.did = 'start'; (function f(n) { T.push(n - l); if (n - l > 60) late.push(did + ' +' + ((n - began) / 1000).toFixed(1) + 's: ' + Math.round(n - l) + ' ms'); l = n; requestAnimationFrame(f); })(l); window.began = l; document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW', bubbles: true }));`);
const list = keys.split(',').filter(Boolean), gap = (Number(secs) * 1000) / (list.length + 1);
for (const k of list) { await sleep(gap);
  // Wheel+6 or Wheel-6: that many clicks, a tenth of a second apart.
  if (k.startsWith('Wheel')) { await read(`did = '${k}'; began = performance.now(); { let n = ${Math.abs(Number(k.slice(5)))}; const f = () => { document.querySelector('canvas').dispatchEvent(new WheelEvent('wheel', { deltaY: ${Number(k.slice(5)) > 0 ? -100 : 100}, bubbles: true, cancelable: true })); if (--n > 0) setTimeout(f, 100); }; f(); }`); continue; }
  await read(`did = '${k}'; began = performance.now(); for (const t of ['keydown','keyup']) document.dispatchEvent(new KeyboardEvent(t, { code: '${k.replace('Shift+', '')}', shiftKey: ${k.startsWith('Shift+')}, bubbles: true }))`); }
await sleep(gap);
console.log(await read(`(() => { const s = T.slice(5).sort((a, b) => a - b); return JSON.stringify({ frames: s.length, median: s[s.length >> 1].toFixed(1), p95: s[Math.floor(s.length * .95)].toFixed(1), p99: s[Math.floor(s.length * .99)].toFixed(1), most: s.slice(-4).map((x) => x.toFixed(0)), at: vantage.at, stage: vantage.stage, furnished: vantage.furnished, error: vantage.error, late }); })()`));
// Headless pages cannot take the pointer.
const bad = [...new Set(log)].filter((l) => !/pointer lock/.test(l));
console.log(bad.length ? bad.slice(0, 6).join('\n') : 'no errors'); end(); await sleep(300); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(bad.length ? 1 : 0);
