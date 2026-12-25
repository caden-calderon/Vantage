// Films takes from film/takes.mjs, and makes the pictures listed there, offscreen on the NVIDIA GPU: every field of the tape, with the sound that belongs to it. Needs no running dev server.
// usage: node scripts/film.mjs OUT_DIR SHAPE NAME ...    SHAPE is wide (2560x1440), tape (1920x1440, 4:3), tall (1088x1920) or WIDTHxHEIGHT; NAME a take, or still:NAME, or still for all of them
//        DRAFT=1 is small, 30 frames a second (DRAFT=12 keeps one frame in 12, to see a route) and has a sheet of one picture a second beside it. SOUND=0 leaves the sound out, SOUND=music adds NAME.music.wav, the tune alone.
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer as listen } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import { stills, takes } from '../film/takes.mjs';

// One at a time on the machine, as in shoot.mjs.
if (!process.env.VANTAGE_GPU) {
  const lock = join(process.env.XDG_RUNTIME_DIR ?? tmpdir(), 'vantage-gpu.lock');
  process.exit(spawnSync('flock', [lock, process.execPath, ...process.argv.slice(1)], { stdio: 'inherit', env: { ...process.env, VANTAGE_GPU: '1' } }).status ?? 1);
}

const [, , out, shape, ...asked] = process.argv, draft = !!process.env.DRAFT, wants = process.env.SOUND ?? '1';
const full = { wide: '2560x1440', tape: '1920x1440', tall: '1088x1920' }[shape] ?? shape, small = { wide: '960x540', tape: '768x576', tall: '576x1024' }[shape];
const [w, h] = (draft && small ? small : full).split('x').map(Number), every = draft ? Math.max(2, Number(process.env.DRAFT)) : 1;
const names = asked.flatMap((n) => (n === 'still' ? Object.keys(stills).map((s) => `still:${s}`) : [n]));
for (const n of names) if (!(n.startsWith('still:') ? stills[n.slice(6)] : takes[n])) throw new Error(`No such take: ${n}`);
mkdirSync(out, { recursive: true });

// Several at once, each in a browser of its own: the card has room for three.
if (names.length > 1) {
  const queue = [...names], many = Number(process.env.JOBS ?? 3);
  let bad = 0;
  await Promise.all(Array.from({ length: Math.min(many, names.length) }, async (_, k) => {
    for (let n; (n = queue.shift());) bad |= await new Promise((r) => spawn(process.execPath, [process.argv[1], out, shape, n], { stdio: 'inherit', env: { ...process.env, PORT: String(5236 + k) } }).on('close', r));
  }));
  process.exit(bad ? 1 : 0);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const vite = await createServer({ server: { port: Number(process.env.PORT ?? 5236), strictPort: true, hmr: false, watch: null }, logLevel: 'error' });
await vite.listen();

/** Frames come in as they are done, not always in order, and go on to whoever takes them now. */
let sink = null;
const door = listen((q, a) => {
  const index = Number(q.url.slice(1)), parts = [];
  q.on('data', (d) => parts.push(d));
  q.on('end', () => { sink?.(index, Buffer.concat(parts), () => a.writeHead(204).end()); });
});
await new Promise((r) => door.listen(0, '127.0.0.1', r));
const into = `http://127.0.0.1:${door.address().port}`;
const encode = (args) => {
  const ff = spawn('ffmpeg', ['-v', 'error', '-y', ...args], { stdio: ['pipe', 'inherit', 'inherit'] }), waiting = new Map();
  let next = 0;
  sink = (index, data, done) => {
    waiting.set(index, [data, done]);
    for (let one; (one = waiting.get(next)); waiting.delete(next++)) { const [d, ok] = one; if (ff.stdin.write(d)) ok(); else ff.stdin.once('drain', ok); }
  };
  return () => new Promise((r, j) => { ff.on('close', (c) => (c ? j(new Error(`ffmpeg: ${c}`)) : r())); ff.stdin.end(); });
};

const profile = mkdtempSync(join(tmpdir(), 'vantage-film-')), port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn('nvidia-offload', ['google-chrome-stable', '--headless=new', '--mute-audio', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--disable-frame-rate-limit', '--disable-gpu-vsync', '--enable-gpu', '--enable-features=Vulkan', '--use-angle=vulkan', `--window-size=${w},${h}`, 'about:blank'], { stdio: 'ignore', detached: true });
const close = () => { try { process.kill(-chrome.pid); } catch {} };
process.on('exit', close);
for (const e of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(e, () => process.exit(1));

let failed = false;
try {
  let page;
  for (let i = 0; i < 60 && !page; i++) { await sleep(200); page = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((x) => x.type === 'page')).catch(() => undefined); }
  if (!page) throw new Error('Chrome did not start');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0; const waiting = new Map(), log = new Set();
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { waiting.get(d.id)?.(d); waiting.delete(d.id); }
    if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(d.params.type)) log.add(d.params.args.map((a) => a.value ?? a.description).join(' '));
    if (d.method === 'Runtime.exceptionThrown') log.add(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const read = async (expression) => {
    const { result, error } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (error || result.exceptionDetails) throw new Error(error?.message ?? result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };
  await Promise.all([send('Runtime.enable'), send('Page.enable')]);
  for (const name of names) {
    // A fresh neighborhood for each, with no prints from the last.
    await send('Page.navigate', { url: `http://localhost:${vite.config.server.port}/?film&look=wide&${process.env.QUERY ?? ''}` });
    let state = {};
    for (let i = 0; i < 300 && !state.ready && !state.error; i++) { await sleep(100); state = JSON.parse(await read('JSON.stringify(window.vantage ?? {})').catch(() => '{}') ?? '{}'); }
    if (!state.ready) throw new Error(`Not ready: ${JSON.stringify(state)} ${[...log].join(' | ').slice(0, 1500)}`);
    const t0 = Date.now(), since = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;
    if (name.startsWith('still:')) {
      const s = stills[name.slice(6)], [sw, sh] = draft ? (s.size ?? [3840, 2160]).map((n) => Math.round(n / 256 ) * 64) : s.size ?? [3840, 2160], file = join(out, `${name.slice(6)}.png`);
      const done = encode(['-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', `${sw}x${sh}`, '-i', '-', '-frames:v', '1', '-pix_fmt', 'rgb24', '-sws_dither', 'ed', '-compression_level', '9', file]);
      await read(`vantage.still(${JSON.stringify(draft ? { ...s, passes: 6 } : s)}, ${sw}, ${sh}, '${into}')`);
      await done();
      console.log(`${file}: ${sw}x${sh}, ${since()}`);
      continue;
    }
    const file = join(out, name), take = takes[name];
    const picture = ['-f', 'rawvideo', '-pix_fmt', 'rgb0', '-s', `${w}x${h}`, '-r', String(60 / every), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709'];
    const done = encode([...picture, ...(draft ? ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20'] : ['-c:v', 'hevc_nvenc', '-preset', 'p5', '-rc', 'constqp', '-qp', '13']), `${file}.mkv`]);
    const said = await read(`vantage.take(${JSON.stringify(take)}, ${w}, ${h}, '${into}', ${every})`);
    await done();
    console.log(`${name}: ${said.frames} frames, ${said.steps} steps, ends at ${said.at.map((x) => x.toFixed(1))}, ${since()}`);
    // Where it went, second by second, for finding what it caught on.
    if (every > 4) console.log((await read('trace.moments.filter((_, i) => i % 60 === 0).map((m) => [m.x, m.z, m.speed])')).map((m, i) => `${i - Math.round(take.warm ?? 2.5)}: ${m.map((x) => x.toFixed(2)).join(' ')}`).join('\n'));
    for (const music of wants === '0' ? [] : wants === 'music' ? [false, true] : [false]) {
      const { wav, bad } = await read(`vantage.score(${music})`);
      writeFileSync(`${file}${music ? '.music' : ''}.wav`, Buffer.from(wav, 'base64'));
      if (bad) console.log(`${name}: ${bad} samples too loud`);
    }
    if (wants !== '0') console.log(`${name}: heard, ${since()}`);
    if (draft) spawnSync('ffmpeg', ['-v', 'error', '-y', '-i', `${file}.mkv`, '-vf', `fps=${process.env.PER ?? 1},scale=480:-2,tile=5x${Math.ceil((take.seconds * Number(process.env.PER ?? 1)) / 5)}`, '-frames:v', '1', `${file}.jpg`]);
  }
  const bad = [...log].filter((l) => !/favicon|404/.test(l));
  if (bad.length) { failed = true; console.log(bad.slice(0, 5).map((l) => '! ' + l.slice(0, 1500)).join('\n')); }
} catch (e) { failed = true; console.error(e); }
close();
door.close();
await vite.close();
await sleep(300);
rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
process.exit(failed ? 1 : 0);
