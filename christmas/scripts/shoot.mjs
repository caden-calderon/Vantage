// Draws frames offscreen on the NVIDIA GPU in headless Chrome, all from one page load.
// usage: node scripts/shoot.mjs OUT_DIR WIDTHxHEIGHT NAME=SECONDS[@VIEW[@WALK_SECONDS]] NAME=time[@VIEW[@MOVE]] NAME=MOVE[@VIEW[@FRAMES[@STRIKE]]] ...
// NEXT=1 sends the next mood down the bridge at the start of a clip, as C does. STRIKE=SEED[,FACING[,METRES]] sets off lightning at the start of every clip,
// and so does the last part of a clip's own job; FACING in radians, right of straight along the bridge; METRES as it comes without it.
// MOVE is side, or a movement from src/core/moves.ts: walk, run, start, stop, turn and so on.
// VIEW is a name from SHOTS, x,z,yaw,pitch, or HOUSE:x,z,turn,pitch (see stand); ~N after it moves the bridge on by N moods, for that job and those after it. Page switches go in QUERY, for example QUERY="msaa=1&flakes=50000".
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

// One at a time on the machine, or timings would measure each other.
if (!process.env.VANTAGE_GPU) {
  const lock = join(process.env.XDG_RUNTIME_DIR ?? tmpdir(), 'vantage-gpu.lock');
  const run = spawnSync('flock', [lock, process.execPath, ...process.argv.slice(1)], { stdio: 'inherit', env: { ...process.env, VANTAGE_GPU: '1' } });
  process.exit(run.status ?? 1);
}

const [, , out, size, ...jobs] = process.argv;
const [w, h] = size.split('x').map(Number);
const base = process.env.VANTAGE_URL ?? 'http://localhost:5230/';
mkdirSync(out, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), 'vantage-'));
const port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn('nvidia-offload', ['google-chrome-stable', '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run',
  ...(process.env.CHROME_FLAGS ?? '--enable-gpu --enable-features=Vulkan --use-angle=vulkan').split(' '), '--hide-scrollbars', `--window-size=${w},${h}`, 'about:blank'], { stdio: 'ignore', detached: true });
// However this ends, take the browser with it.
const close = () => { try { process.kill(-chrome.pid); } catch {} };
process.on('exit', close);
for (const e of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(e, () => process.exit(1));
process.stdout.on('error', () => process.exit(1));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = false;
try {
  let page;
  for (let i = 0; i < 60 && !page; i++) {
    await sleep(200);
    page = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((x) => x.type === 'page')).catch(() => undefined);
  }
  if (!page) throw new Error('Chrome did not start');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0; const waiting = new Map(); let log = [];
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { waiting.get(d.id)?.(d); waiting.delete(d.id); }
    if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'warn'].includes(d.params.type)) log.push(d.params.args.map((a) => a.value ?? a.description).join(' '));
    if (d.method === 'Runtime.exceptionThrown') log.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error') log.push(d.params.entry.text);
  };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const read = async (e) => (await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true })).result?.result?.value;
  await Promise.all([send('Runtime.enable'), send('Page.enable'), send('Log.enable'), send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false })]);
  await send('Page.navigate', { url: `${base}?test&${process.env.QUERY ?? ''}` });
  const t0 = Date.now(); let state = {};
  while (Date.now() - t0 < Number(process.env.WAIT ?? 15000) && !state.ready && !state.error) {
    await sleep(100);
    state = JSON.parse(await read('JSON.stringify(window.vantage ?? {})') ?? '{}');
  }
  if (!state.ready) throw new Error(`Not ready: ${JSON.stringify(state)} ${log.join(' | ').slice(0, 1500)}`);
  console.log(`${state.adapter}, built in ${((Date.now() - t0) / 1000).toFixed(1)} s; marks: ${await read("performance.getEntriesByType('mark').map((m) => m.name + ' ' + Math.round(m.startTime)).join(', ')")}`);
  const moves = await read('vantage.moves') ?? ['walk'];
  // EVAL runs in the page before the first job; `scene` is the bridge.
  if (process.env.EVAL) await read(`((scene) => { ${process.env.EVAL} })(vantage.inside())`);
  // HOUSE:x,z[,turn[,pitch[,up]]] stands on a lot (up: metres over the lot's ground, for the floor upstairs), in its own metres: x as in tools/plan.py, z out from the front, looking at the house and turned by so many radians.
  const { lots } = JSON.parse(readFileSync(new URL('../plan/plan.json', import.meta.url)));
  const stand = (v) => { const [name, rest] = v.split(':'); if (!rest) return v; const l = lots.find((o) => o.name === name), [x, z, turn = 0, pitch = 0, up] = rest.split(',').map(Number), c = Math.cos(l.yaw), s = Math.sin(l.yaw); return [l.x + x * c + z * s, l.z - x * s + z * c, l.yaw + turn, pitch, ...(up === undefined ? [] : [l.y + up])].map((n) => n.toFixed(3)).join(','); };
  for (const job of jobs) {
    const [name, spec] = job.split('='), [kind, place = name, extra = '', strike = process.env.STRIKE] = spec.split('@'), [said, mood] = place.split('~'), where = stand(said), at = where.includes(',') ? `[${where}]` : `'${where}'`;
    const t1 = Date.now();
    if (mood) await read(`vantage.mood(${mood})`);
    if (kind === 'time') {
      const r = await read(`vantage.time(${at}, ${w}, ${h}, '${extra || 'walk'}').then(JSON.stringify)`);
      const { median, p95 } = JSON.parse(r ?? '{}');
      console.log(`${name}: GPU ${median?.toFixed(1)} ms median, ${p95?.toFixed(1)} ms p95 at ${w}x${h}`);
    } else if (kind === 'side' || moves.includes(kind)) {
      const n = Number(extra || 120), dir = join(out, name);
      mkdirSync(dir, { recursive: true });
      if (process.env.NEXT) await read('vantage.nextMood()');
      if (strike) await read(`vantage.strike(${strike})`);
      for (let i = 0; i < n; i++) writeFileSync(join(dir, `${String(i).padStart(4, '0')}.jpg`), Buffer.from((await read(`vantage.clip(${at}, '${kind}', ${i}, ${w}, ${h})`)).split(',')[1], 'base64'));
      console.log(`${name}: ${n} frames, ${Date.now() - t1} ms`);
    } else {
      const url = await read(`vantage.shoot(${at}, ${kind}, ${w}, ${h}, ${extra || 0})`);
      if (process.env.METER) console.log(`${name}: exposure ${(await read('vantage.exposure()'))?.map((x) => x.toFixed(4)).join(' ')}`);
      if (!url) { failed = true; console.log(`${name}: nothing drawn`); } else writeFileSync(join(out, `${name}.png`), Buffer.from(url.split(',')[1], 'base64'));
      console.log(`${name}: ${Date.now() - t1} ms`);
    }
  }
  // SAY is an expression, worked out in the page at the end and printed.
  if (process.env.SAY) console.log(await read(`((scene) => JSON.stringify(${process.env.SAY}))(vantage.inside())`));
  const bad = [...new Set(log)].filter((l) => !/favicon|404/.test(l));
  if (bad.length) { failed = true; console.log(bad.slice(0, 5).map((l) => '! ' + l.slice(0, 1500)).join('\n')); }
} catch (e) { failed = true; console.error(e.message); }
close();
await sleep(300);
rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
process.exit(failed ? 1 : 0);
