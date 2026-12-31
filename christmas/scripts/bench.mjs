// Two builds of the page side by side in one headless Chrome on the NVIDIA GPU: what they cost, and how far their pictures differ.
// usage: node scripts/bench.mjs time OUT_DIR A_DIR B_DIR [VIEW ...]     GPU time by pass, CPU, garbage and memory, in turns A B A B
//        node scripts/bench.mjs parts OUT_DIR DIR VIEW 'NAME::SCRIPT::UNDO' ...   what each part costs: with and without it, in turns
//        node scripts/bench.mjs play OUT_DIR A_DIR B_DIR           the page as a visitor gets it: download, load, then walking and turning for 12 s
//        node scripts/bench.mjs look OUT_DIR A_DIR B_DIR [NAME=SECONDS[@VIEW[@WALK_SECONDS]] | NAME=MOVE@VIEW@FRAMES ...]
// A_DIR and B_DIR are built pages (pnpm vite build --outDir DIR). Page switches: QA and QB, for example QB="flakes=100000".
// JA and JB: a line of script run in either page first, with `scene` at hand, for example JB="scene.solids.deck.mesh.visible = false".
// SIZE=1680x945  ROUNDS=3  FRAMES=140  MOVE=walk  GAIN=8 (how much the difference picture is amplified)
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize, resolve } from 'node:path';

if (!process.env.VANTAGE_GPU) {
  const lock = join(process.env.XDG_RUNTIME_DIR ?? tmpdir(), 'vantage-gpu.lock');
  const run = spawnSync('flock', [lock, process.execPath, ...process.argv.slice(1)], { stdio: 'inherit', env: { ...process.env, VANTAGE_GPU: '1' } });
  process.exit(run.status ?? 1);
}

const [, , mode, out, dirA, ...rest] = process.argv;
const [dirB, ...jobs] = mode === 'parts' ? [dirA, ...rest] : rest;
const [w, h] = (process.env.SIZE ?? '1680x945').split('x').map(Number);
const rounds = Number(process.env.ROUNDS ?? 3), count = Number(process.env.FRAMES ?? 140), gain = Number(process.env.GAIN ?? 8);
mkdirSync(out, { recursive: true });

const types = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.avif': 'image/avif', '.glb': 'model/gltf-binary', '.wasm': 'application/wasm' };
/** Serves a built page. Isolated from other origins, which gives the page a finer clock. */
const serve = (dir) => new Promise((done) => {
  const root = resolve(dir);
  const server = createServer((q, r) => {
    const path = normalize(decodeURIComponent(new URL(q.url, 'http://x').pathname)), file = join(root, path === '/' ? 'index.html' : path);
    if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) { r.writeHead(404).end(); return; }
    r.writeHead(200, { 'Content-Type': types[extname(file)] ?? 'application/octet-stream', 'Content-Length': statSync(file).size, 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
    createReadStream(file).pipe(r);
  }).listen(0, '127.0.0.1', () => done({ server, url: `http://127.0.0.1:${server.address().port}/` }));
});

/** Runs in the page before anything else: times every pass, and counts what is made and uploaded. */
const probe = () => {
  const P = (window.__probe = { on: false, passes: [], frames: [], uploads: 0, submits: 0, drawn: 0, textures: 0, buffers: 0, pipelines: 0, big: [], frames0: [], cpu0: [] });
  let device = null, sets = [], used = 0;
  const PER = 4096, bytes = { rgba16float: 8, rgba8unorm: 4, 'rgba8unorm-srgb': 4, bgra8unorm: 4, r8unorm: 1, rg8unorm: 2, depth24plus: 4, 'depth24plus-stencil8': 4, depth32float: 4, rg11b10ufloat: 4, rgb10a2unorm: 4, r16float: 2, rg16float: 4, rgba32float: 16, r32float: 4, 'bc7-rgba-unorm': 1, 'bc5-rg-unorm': 1, 'bc4-r-unorm': 0.5, 'bc1-rgba-unorm': 0.5 };
  const names = new WeakMap(), wrap = (proto, name, f) => { const old = proto[name]; proto[name] = function (...a) { return f.call(this, old, a); }; };
  wrap(GPUAdapter.prototype, 'requestDevice', async function (old, a) { return (device = await old.apply(this, a)); });
  const sizeOf = (d) => {
    const s = d.size, W = s.width ?? s[0], H = s.height ?? s[1] ?? 1, D = s.depthOrArrayLayers ?? s[2] ?? 1;
    let n = 0;
    for (let m = 0; m < (d.mipLevelCount ?? 1); m++) n += Math.max(1, W >> m) * Math.max(1, H >> m) * (d.dimension === '3d' ? Math.max(1, D >> m) : D);
    if (!(d.format in bytes)) console.warn('probe: unknown format', d.format);
    return n * (bytes[d.format] ?? 4) * (d.sampleCount ?? 1);
  };
  const note = (t, d) => `${d.label || 'texture'} ${d.size.width ?? d.size[0]}x${d.size.height ?? d.size[1]}${d.sampleCount > 1 ? 'x' + d.sampleCount : ''} ${d.format}`;
  for (const [method, key, size] of [['createTexture', 'textures', sizeOf], ['createBuffer', 'buffers', (d) => d.size]]) wrap(GPUDevice.prototype, method, function (old, a) {
    const n = size(a[0]), item = [key === 'textures' ? note(null, a[0]) : `buffer ${a[0].label ?? ''}`, n], made = old.apply(this, a), destroy = made.destroy;
    P[key] += n; P.big.push(item);
    if (key === 'textures') names.set(made, item[0]);
    let gone = false;
    made.destroy = function () { if (!gone) { gone = true; P[key] -= n; P.big.splice(P.big.indexOf(item), 1); } return destroy.call(made); };
    return made;
  });
  wrap(GPUTexture.prototype, 'createView', function (old, a) { const v = old.apply(this, a); names.set(v, names.get(this) ?? 'screen'); return v; });
  for (const m of ['createRenderPipeline', 'createRenderPipelineAsync', 'createComputePipeline', 'createComputePipelineAsync']) wrap(GPUDevice.prototype, m, function (old, a) { P.pipelines++; return old.apply(this, a); });
  wrap(GPUQueue.prototype, 'writeBuffer', function (old, a) { if (P.on) { const k = a[0].label + ' ' + a[0].size; P.by ??= {}; P.by[k] = (P.by[k] ?? 0) + (a[4] !== undefined ? a[4] * (a[2].BYTES_PER_ELEMENT ?? 1) : (a[2].byteLength ?? 0)); } P.uploads += a[4] !== undefined ? a[4] * (a[2].BYTES_PER_ELEMENT ?? 1) : (a[2].byteLength ?? 0); return old.apply(this, a); });
  wrap(GPUQueue.prototype, 'submit', function (old, a) { P.submits++; return old.apply(this, a); });
  const slot = () => { if (used % PER === 0 && sets.length <= used / PER) sets.push(device.createQuerySet({ type: 'timestamp', count: PER })); const at = used; used += 2; return { querySet: sets[Math.floor(at / PER)], beginningOfPassWriteIndex: at % PER, endOfPassWriteIndex: (at % PER) + 1 }; };
  const timed = (d, name) => { const old = d.timestampWrites; d.timestampWrites = slot(); P.passes.push({ frame: P.frames.length, name }); return () => { d.timestampWrites = old; }; };
  wrap(GPUCommandEncoder.prototype, 'beginRenderPass', function (old, a) {
    if (!P.on) return old.apply(this, a);
    const c = [...a[0].colorAttachments][0], undo = timed(a[0], (c?.resolveTarget ? 'solids: ' : '') + (names.get(c?.resolveTarget ?? c?.view) ?? 'screen'));
    try { return old.apply(this, a); } finally { undo(); }
  });
  wrap(GPUCommandEncoder.prototype, 'beginComputePass', function (old, a) {
    if (!P.on) return old.apply(this, a);
    const d = a[0] ?? {}, undo = timed(d, d.label || 'compute');
    try { return old.call(this, d); } finally { undo(); }
  });
  // Headless Chrome cannot put frames of one card on screen with the other, so a page that would is given a plain texture instead.
  const sized = new WeakMap();
  wrap(GPUCanvasContext.prototype, 'configure', function (old, a) { sized.set(this, { cfg: a[0] }); return old.apply(this, a); });
  wrap(GPUCanvasContext.prototype, 'getCurrentTexture', function () {
    const s = sized.get(this), { width, height } = this.canvas;
    if (s.texture?.width !== width || s.texture.height !== height) { s.texture?.destroy(); s.texture = s.cfg.device.createTexture({ label: 'screen', size: [width, height], format: s.cfg.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }); }
    return s.texture;
  });
  // The page's own work each frame, without the wait for the GPU.
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (f) => raf((t) => {
    const passes = P.passes.length, heap = performance.memory?.usedJSHeapSize ?? 0, t0 = performance.now();
    f(t);
    const cpu = performance.now() - t0;
    if (window.vantage?.frame) { P.frames0.push(t0); P.cpu0.push(cpu); }
    if (P.on && P.passes.length > passes) P.frames.push({ cpu, heap: (performance.memory?.usedJSHeapSize ?? 0) - heap });
  });
  P.start = () => { P.passes = []; P.frames = []; P.uploads = 0; P.submits = 0; used = 0; P.on = true; };
  P.stop = async () => {
    P.on = false;
    const ms = new Float64Array(used), n = Math.ceil(used / PER);
    for (let i = 0; i < n; i++) {
      const size = PER * 8, resolve = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = device.createCommandEncoder(), here = Math.min(PER, used - i * PER);
      e.resolveQuerySet(sets[i], 0, here, resolve, 0); e.copyBufferToBuffer(resolve, 0, read, 0, size);
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(read.getMappedRange()), first = window.__t0 ?? (window.__t0 = t[0]);
      for (let k = 0; k < here; k++) ms[i * PER + k] = Number(t[k] - first) / 1e6;
      resolve.destroy(); read.destroy();
    }
    return { frames: P.frames, passes: P.passes.map((p, i) => [p.frame, p.name, ms[i * 2], ms[i * 2 + 1]]), uploads: P.uploads, submits: P.submits, textures: P.textures, buffers: P.buffers, pipelines: P.pipelines };
  };
};

const sites = await Promise.all([serve(dirA), serve(dirB)]);
const profile = mkdtempSync(join(tmpdir(), 'vantage-')), port = 9800 + Math.floor(Math.random() * 100);
const chrome = spawn('nvidia-offload', ['google-chrome-stable', '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--enable-precise-memory-info',
  '--enable-gpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
  // Frame after frame without a pause: with time to spare the card slows its clock, and light work then looks as dear as heavy work.
  ...(process.env.PACED || mode === 'play' ? [] : ['--disable-gpu-vsync', '--disable-frame-rate-limit']), `--window-size=${w},${h}`, 'about:blank'], { stdio: 'ignore', detached: true });
const close = () => { try { process.kill(-chrome.pid); } catch {} };
process.on('exit', close);
for (const e of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(e, () => process.exit(1));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function open(url, query, playing = false) {
  let target;
  for (let i = 0; i < 60 && !target; i++) { await sleep(200); target = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' }).then((r) => r.json()).catch(() => undefined); }
  if (!target) throw new Error('Chrome did not start');
  const ws = new WebSocket(target.webSocketDebuggerUrl), waiting = new Map(), log = [];
  let id = 0, loaded = 0;
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { waiting.get(d.id)?.(d); waiting.delete(d.id); }
    if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(d.params.type)) log.push(d.params.args.map((a) => a.value ?? a.description).join(' '));
    if (d.method === 'Network.loadingFinished') loaded += d.params.encodedDataLength;
    if (d.method === 'Runtime.exceptionThrown') log.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const read = async (e) => { const r = (await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true })).result; if (r?.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r?.result?.value; };
  await Promise.all([send('Runtime.enable'), send('Page.enable'), send('Network.enable')]);
  await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `(${probe})()` });
  await send('Page.navigate', { url: `${url}?${playing ? '' : 'test&'}${query ?? ''}` });
  const t0 = Date.now(); let state = {};
  while (Date.now() - t0 < 30000 && !state.ready && !state.frame && !state.error) { await sleep(50); state = JSON.parse((await read('JSON.stringify(window.vantage ?? {})')) ?? '{}'); }
  if (!state.ready && !state.frame) throw new Error(`Not ready: ${JSON.stringify(state)} ${log.join(' | ').slice(0, 2500)}`);
  return { read, send, log, loaded: () => loaded, shut: () => send('Page.close'), front: () => send('Page.bringToFront'), marks: await read("performance.getEntriesByType('mark').map((m) => m.name + ' ' + Math.round(m.startTime)).join(', ') + ', ready ' + Math.round(performance.now())") };
}

// A hot laptop halves its clock from one minute to the next, so times are also given as they would be at one fixed clock.
const CLOCK = 1650, clocks = [];
const watch = spawn('nvidia-smi', ['--query-gpu=clocks.gr', '--format=csv,noheader,nounits', '-lms', '100'], { stdio: ['ignore', 'pipe', 'ignore'] });
watch.stdout.on('data', (d) => { for (const x of d.toString().split('\n')) if (Number(x)) clocks.push([Date.now(), Number(x)]); });
process.on('exit', () => watch.kill());
const clockSince = (t) => { const c = clocks.filter((x) => x[0] >= t).map((x) => x[1]); return c.length ? c.reduce((a, b) => a + b, 0) / c.length : CLOCK; };

const sorted = (a) => [...a].sort((x, y) => x - y), pick = (a, q) => sorted(a)[Math.min(a.length - 1, Math.floor(a.length * q))] ?? 0;
// Older builds take only a count.
const steps = (n) => `...(vantage.moves ? ['${process.env.MOVE ?? 'walk'}', ${n}] : [${n}])`;
// HOUSE:x,z[,turn[,pitch[,up]]] stands on a lot, as in shoot.mjs.
const { lots } = JSON.parse(readFileSync(new URL('../plan/plan.json', import.meta.url)));
const stand = (v) => { const [name, rest] = v.split(':'); if (!rest) return v; const l = lots.find((o) => o.name === name); if (!l) throw new Error(`No house is called ${name}`); const [x, z, turn = 0, pitch = 0, up] = rest.split(',').map(Number), c = Math.cos(l.yaw), s = Math.sin(l.yaw); return [l.x + x * c + z * s, l.z - x * s + z * c, l.yaw + turn, pitch, ...(up === undefined ? [] : [l.y + up])].map((n) => n.toFixed(3)).join(','); };
const where = (v) => { const at = stand(v); return at.includes(',') ? `[${at}]` : `'${at}'`; };
let failed = false;
try {
  if (mode === 'play') {
    const seen = [[], []];
    for (let r = 0; r < rounds; r++) for (const i of r % 2 ? [1, 0] : [0, 1]) {
      const p = await open(sites[i].url, [process.env.QA, process.env.QB][i], true);
      const first = await p.read('__probe.frames0[0]');
      await sleep(500);
      const at = await p.read('performance.now()'), key = (type, code) => p.send('Input.dispatchKeyEvent', { type, code, key: code, windowsVirtualKeyCode: code.charCodeAt(3) });
      await key('keyDown', 'KeyW'); await sleep(8000);
      // Look round once, as with the mouse.
      await p.read(`(async () => { Object.defineProperty(document, 'pointerLockElement', { get: () => document.querySelector('canvas'), configurable: true }); for (let i = 0; i < 180; i++) { await new Promise((r) => requestAnimationFrame(r)); document.dispatchEvent(new MouseEvent('mousemove', { movementX: 19 })); } })()`);
      await key('keyUp', 'KeyW');
      const f = await p.read('__probe.frames0'), c = await p.read('__probe.cpu0'), walk = f.map((t, k) => [t - f[k - 1], c[k], t]).filter((x) => x[2] > at + 100);
      const early = f.map((t, k) => [t - f[k - 1], c[k], t]).filter((x) => x[2] <= at + 100).slice(1);
      seen[i].push({ first, mb: p.loaded() / 1e6, marks: p.marks, start: Math.max(...c.slice(0, 3)), early: Math.max(...early.map((x) => x[0])), late: walk.filter((x) => x[0] > 25).length, worst: Math.max(...walk.map((x) => x[0])), cpu: pick(walk.map((x) => x[1]), 0.5), cpu99: pick(walk.map((x) => x[1]), 0.99), most: Math.max(...walk.map((x) => x[1])), n: walk.length });
      if (p.log.length) console.log(`! ${['A', 'B'][i]}: ${p.log[0].slice(0, 500)}`);
      await p.shut();
    }
    seen.forEach((s, i) => { console.log(`${'AB'[i]} ${[dirA, dirB][i]}`); for (const x of s) console.log(`   ${x.mb.toFixed(1)} MB, first frame begun at ${x.first.toFixed(0)} ms and took ${x.start.toFixed(0)} ms, longest wait in the first half second ${x.early.toFixed(0)} ms | walking: ${x.n} frames, ${x.late} later than 25 ms, worst ${x.worst.toFixed(0)}; page work ${x.cpu.toFixed(2)} ms median, ${x.cpu99.toFixed(2)} p99, ${x.most.toFixed(1)} most | ${x.marks}`); });
    close();
    for (const x of sites) x.server.close();
    await sleep(300);
    rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
    process.exit(0);
  }
  const pages = [await open(sites[0].url, process.env.QA), ...(mode === 'parts' ? [] : [await open(sites[1].url, process.env.QB)])], letters = ['A', 'B'];
  for (const [i, script] of [process.env.JA, process.env.JB].entries()) if (script) await pages[i].read(`{ const scene = vantage.inside(); ${script}; } 1`);
  pages.forEach((p, i) => console.log(`${letters[i]} ${[dirA, dirB][i]} ${[process.env.QA, process.env.QB][i] ?? ''}: ${p.marks}`));
  if (mode === 'parts') {
    const p = pages[0], [view, ...parts] = jobs;
    const run = async (script) => {
      await p.read(`{ const scene = vantage.inside(); ${script}; } 1`);
      await p.read(`vantage.time(${where(view)}, ${w}, ${h}, ${steps(12)}).then(() => 1)`);
      await p.read('__probe.start()');
      const began = Date.now() + 100;
      await p.read(`vantage.time(${where(view)}, ${w}, ${h}, ${steps(count)}).then(() => 1)`);
      const scale = clockSince(began) / CLOCK, got = await p.read('__probe.stop()'), by = new Map();
      for (const [f, name, a, b] of got.passes) if (f >= 5) (by.get(name) ?? by.set(name, []).get(name)).push((b - a) * scale);
      return { by: new Map([...by].map(([n, v]) => [n, pick(v, 0.5)])), cpu: pick(got.frames.map((f) => f.cpu), 0.5) };
    };
    await run('0');
    for (const part of parts) {
      const [name, script, undo] = part.split('::'), saved = new Map(); let cpu = 0;
      for (let r = 0; r < rounds; r++) {
        const without = await run(script), withIt = await run(undo);
        cpu += (withIt.cpu - without.cpu) / rounds;
        for (const [n, ms] of withIt.by) saved.set(n, (saved.get(n) ?? 0) + (ms - (without.by.get(n) ?? 0)) / rounds);
      }
      console.log(`${name}: ${[...saved].filter((x) => Math.abs(x[1]) > 0.04).map((x) => `${x[1].toFixed(2)} ${x[0]}`).join(', ')}, CPU ${cpu.toFixed(2)}`);
    }
  } else if (mode === 'time') {
    const all = {};
    for (const view of jobs.length ? jobs : ['hero']) {
      const seen = pages.map(() => ({ total: [], fixed: [], clock: [], cpu: [], heap: [], passes: new Map(), last: null }));
      for (let r = 0; r < rounds; r++) for (const i of r % 2 ? [1, 0] : [0, 1]) {
        const p = pages[i], s = seen[i];
        await p.front();
        if (r === 0) await p.read(`vantage.time(${where(view)}, ${w}, ${h}, ${steps(40)}).then(() => 1)`);
        await p.read('__probe.start()');
        const began = Date.now() + 150;
        await p.read(`vantage.time(${where(view)}, ${w}, ${h}, ${steps(count)}).then(() => 1)`);
        const clock = clockSince(began), got = (s.last = await p.read('__probe.stop()')), frames = new Map();
        s.clock.push(clock);
        for (const [f, name, a, b] of got.passes) {
          if (f < 20) continue;
          const o = frames.get(f) ?? { a: Infinity, b: -Infinity, by: new Map() };
          o.a = Math.min(o.a, a); o.b = Math.max(o.b, b); o.by.set(name, (o.by.get(name) ?? 0) + b - a); frames.set(f, o);
        }
        for (const o of frames.values()) { s.total.push(o.b - o.a); s.fixed.push(((o.b - o.a) * clock) / CLOCK); for (const [n, ms] of o.by) (s.passes.get(n) ?? s.passes.set(n, []).get(n)).push((ms * clock) / CLOCK); }
        got.frames.slice(20).forEach((f) => { s.cpu.push(f.cpu); if (f.heap > 0) s.heap.push(f.heap); });
      }
      const gpu = execFileSync('nvidia-smi', ['--query-gpu=clocks.gr,temperature.gpu,utilization.gpu', '--format=csv,noheader']).toString().trim();
      console.log(`\n${view} at ${w}x${h}, ${rounds} rounds (${gpu})`);
      seen.forEach((s, i) => {
        const l = s.last, frames = l.frames.length;
        console.log(`${letters[i]} GPU at ${CLOCK} MHz ${pick(s.fixed, 0.5).toFixed(2)} ms median, ${pick(s.fixed, 0.95).toFixed(2)} p95, ${pick(s.fixed, 1).toFixed(2)} max (as run ${pick(s.total, 0.5).toFixed(2)}, ${s.clock.map((c) => c.toFixed(0)).join(' ')} MHz) | CPU ${pick(s.cpu, 0.5).toFixed(2)} median, ${pick(s.cpu, 0.95).toFixed(2)} p95 | garbage ${(s.heap.reduce((a, b) => a + b, 0) / s.cpu.length / 1024).toFixed(0)} KB, upload ${(l.uploads / frames / 1024).toFixed(1)} KB, ${(l.submits / frames).toFixed(1)} submits a frame | textures ${(l.textures / 2 ** 20).toFixed(0)} MB, buffers ${(l.buffers / 2 ** 20).toFixed(0)} MB, ${l.pipelines} pipelines`);
        const rows = [...s.passes].map(([n, v]) => [n, v.reduce((a, b) => a + b, 0) / s.total.length, pick(v, 0.5)]).sort((a, b) => b[1] - a[1]);
        console.log(rows.filter((x) => x[1] > 0.015).map((x) => `    ${x[1].toFixed(2)} ${x[0]}`).join('\n'));
        (all[view] ??= {})[letters[i]] = { median: pick(s.fixed, 0.5), p95: pick(s.fixed, 0.95), max: pick(s.fixed, 1), asRun: pick(s.total, 0.5), clock: s.clock, cpu: pick(s.cpu, 0.5), passes: Object.fromEntries(rows.map((x) => [x[0], x[1]])) };
      });
    }
    if (process.env.BIG) for (const p of pages) console.log(await p.read('__probe.big.sort((a, b) => b[1] - a[1]).slice(0, 40).map((b) => (b[1] / 2 ** 20).toFixed(1) + " " + b[0]).join("\\n") + "\\nuploads\\n" + Object.entries(__probe.by ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 12).map((x) => x.join(" ")).join("\\n")'));
    writeFileSync(join(out, 'time.json'), JSON.stringify(all, null, 1));
  } else {
    const views = ['hero=20', 'rail=20', 'lion=20', 'deck=20', 'up=20', 'lake=20@2.9,38.2,-0.35,-0.15'];
    const raw = (file) => execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], { maxBuffer: 1 << 28 });
    /** PSNR of the pictures as they are, and after averaging 8 by 8 pixels: the second forgives grain and tells of a shift in tone. */
    const differ = (a, b) => {
      let sum = 0, most = 0; const n = a.length, cw = Math.floor(w / 8), blocks = new Float64Array(cw * Math.floor(h / 8) * 3);
      for (let i = 0; i < n; i++) {
        const d = a[i] - b[i]; sum += d * d; if (Math.abs(d) > most) most = Math.abs(d);
        const px = Math.floor(i / 3), x = Math.floor((px % w) / 8), y = Math.floor(Math.floor(px / w) / 8);
        if (x < cw && y < Math.floor(h / 8)) blocks[(y * cw + x) * 3 + (i % 3)] += d;
      }
      let soft = 0, worst = 0; for (const v of blocks) { const d = v / 64; soft += d * d; worst = Math.max(worst, Math.abs(d)); }
      const db = (m) => (m === 0 ? 'same' : (10 * Math.log10(65025 / m)).toFixed(1));
      return { psnr: db(sum / n), soft: db(soft / blocks.length), most, worst: worst.toFixed(1) };
    };
    for (const job of jobs.length ? jobs : views) {
      const [name, spec] = job.split('='), [kind, at = name, extra = ''] = spec.split('@'), moving = Number.isNaN(Number(kind));
      const frames = moving ? Number(extra || 40) : 1, ext = moving ? 'jpg' : 'png', files = [[], []];
      for (let i = 0; i < 2; i++) {
        await pages[i].front();
        if (moving) mkdirSync(join(out, `${name}-${letters[i]}`), { recursive: true });
        for (let f = 0; f < frames; f++) {
          const url = await pages[i].read(moving ? `vantage.clip(${where(at)}, '${kind}', ${f}, ${w}, ${h})` : `vantage.shoot(${where(at)}, ${kind}, ${w}, ${h}, ${extra || 0})`);
          const file = moving ? join(out, `${name}-${letters[i]}`, `${String(f).padStart(4, '0')}.jpg`) : join(out, `${name}-${letters[i]}.${ext}`);
          writeFileSync(file, Buffer.from(url.split(',')[1], 'base64')); files[i].push(file);
        }
      }
      if (moving) { const d = files[0].map((a, f) => (f % 8 === 0 ? differ(raw(a), raw(files[1][f])) : null)).filter(Boolean); console.log(`${name}: ${frames} frames, PSNR ${d.map((x) => x.psnr).join(' ')}, 8x8 ${d.map((x) => x.soft).join(' ')}`); continue; }
      const d = differ(raw(files[0][0]), raw(files[1][0]));
      console.log(`${name}: PSNR ${d.psnr} dB, 8x8 averages ${d.soft} dB, largest difference ${d.most} a pixel, ${d.worst} an 8x8 block`);
      execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', files[0][0], '-i', files[1][0], '-filter_complex', `[0]format=gbrp[a];[1]format=gbrp[b];[a][b]blend=all_mode=difference,lutrgb=r='val*${gain}':g='val*${gain}':b='val*${gain}'`, '-frames:v', '1', join(out, `${name}-diff.png`)]);
    }
  }
  const bad = [...new Set(pages.flatMap((p, i) => p.log.map((l) => `${letters[i]}: ${l}`)))];
  if (bad.length) { failed = true; console.log(bad.slice(0, 6).map((l) => '! ' + l.slice(0, 1800)).join('\n')); }
} catch (e) { failed = true; console.error(e.message); }
close();
for (const s of sites) s.server.close();
await sleep(300);
rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
process.exit(failed ? 1 : 0);
