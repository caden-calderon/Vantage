// What each part of the picture costs: times a view with everything, then with one thing left out at a time, all in one page. The card's clock is noted beside each, and whole runs are repeated to show the drift.
// usage: node scripts/parts.mjs [VIEW] [WIDTHxHEIGHT] [FRAMES] [PART+PART ...]
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
if (!process.env.VANTAGE_GPU) { const run = spawnSync('flock', [join(process.env.XDG_RUNTIME_DIR ?? tmpdir(), 'vantage-gpu.lock'), process.execPath, ...process.argv.slice(1)], { stdio: 'inherit', env: { ...process.env, VANTAGE_GPU: '1' } }); process.exit(run.status ?? 1); }
const [, , view = 'hero', size = '1680x945', count = '70'] = process.argv, [w, h] = size.split('x').map(Number);
const profile = mkdtempSync(join(tmpdir(), 'vparts-')), port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn('nvidia-offload', ['google-chrome-stable', '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--enable-gpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--enable-dawn-features=allow_unsafe_apis,disable_timestamp_query_conversion', `--window-size=${w},${h}`, 'about:blank'], { stdio: 'ignore', detached: true });
const close = () => { try { process.kill(-chrome.pid); } catch {} }; process.on('exit', close);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let page; for (let i = 0; i < 60 && !page; i++) { await sleep(200); page = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((x) => x.type === 'page')).catch(() => undefined); }
const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; });
let id = 0; const wait = new Map(); ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) { wait.get(d.id)?.(d); wait.delete(d.id); } };
const send = (method, params = {}) => new Promise((r) => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const read = async (e) => (await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true })).result?.result?.value;
await send('Page.enable'); await send('Page.navigate', { url: `${process.env.VANTAGE_URL ?? 'http://localhost:5230/'}?test&${process.env.QUERY ?? ''}` });
for (let i = 0; i < 150 && !(await read('window.vantage?.ready === true')); i++) await sleep(100);
await read(`window.S = vantage.inside(); window.keep = new Map(); window.off = (l) => { for (const o of l) { keep.set(o, o.layers.mask); o.layers.mask = 0; } }; window.on = () => { for (const [o, m] of keep) o.layers.mask = m; keep.clear(); }; window.kids = (s) => s.children;`);
const only = process.argv[5]?.split('+'); const parts = { all: '[]', ground: 'S.land.meshes', solids: 'kids(S.solids.scene)', trees: 'kids(S.trees.scene)', bulbs: '[S.bulbs.sparks, S.bulbs.glass]', flakes: 'kids(S.snow.scene).slice(1)', 'air and flakes': 'kids(S.snow.scene)', 'all solids': '[...S.land.meshes, ...kids(S.solids.scene), ...kids(S.trees.scene), S.bulbs.sparks, S.bulbs.glass]', 'all again': '[]' };
const clock = () => execFileSync('nvidia-smi', ['--query-gpu=clocks.gr,utilization.gpu,temperature.gpu', '--format=csv,noheader']).toString().trim();
let whole = 0;
for (const [name, list] of Object.entries(parts)) {
  if (only && !only.includes(name)) continue;
  await read(`off(${list})`);
  const r = JSON.parse(await read(`vantage.time(${view.includes(',') ? `[${view}]` : `'${view}'`}, ${w}, ${h}, 'walk', ${count}).then(JSON.stringify)`) ?? '{}');
  const c = clock();
  await read('on()');
  if (name === 'all') whole = r.median;
  console.log(`${name.padEnd(16)} ${r.median?.toFixed(2)} ms median, ${r.p95?.toFixed(2)} p95${name.startsWith('all') && name !== 'all solids' ? '' : `   without it: ${(whole - r.median).toFixed(2)} saved`}   (${c})`);
}
close(); await sleep(300); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(0);
