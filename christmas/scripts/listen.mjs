// Plays the soundscape into WAV files in headless Chrome, faster than real time, and measures them. Needs no GPU and no running dev server.
// usage: ~/.cache/vantage-agents/cpu node scripts/listen.mjs [OUT_DIR] [SCENARIO[@SEED] ...]    scenarios are listed in src/audio/testing.ts; all of them without any
//        live runs the page's own Sound, muted, on a real clock, and says whether anything went wrong
// COST=1 plays one at a time with few interruptions, so the share of a core it prints is the graph's own.
import { execFile, spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { createServer } from 'vite';

const run = promisify(execFile), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const [out = 'out/audio', ...asked] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const server = await createServer({ server: { port: Number(process.env.PORT ?? 5233), strictPort: true, hmr: false, watch: null }, logLevel: 'error' });
await server.listen();
const base = `http://localhost:${server.config.server.port}/`;
const profile = mkdtempSync(join(tmpdir(), 'vantage-carols-')), port = 9800 + Math.floor(Math.random() * 190);
const chrome = spawn('google-chrome-stable', ['--headless=new', '--disable-gpu', '--mute-audio', '--autoplay-policy=no-user-gesture-required', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', 'about:blank'], { stdio: 'ignore', detached: true });
const close = () => { try { process.kill(-chrome.pid); } catch {} };
process.on('exit', close);
for (const e of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(e, () => process.exit(1));

/** A tab of its own for each scenario, so several can play at once. */
async function tab() {
  const { webSocketDebuggerUrl } = await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(`${base}@vite/client`)}`, { method: 'PUT' }).then((r) => r.json());
  const ws = new WebSocket(webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0; const waiting = new Map();
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { waiting.get(d.id)?.(d); waiting.delete(d.id); }
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type !== 'debug') console.log(`  ${d.params.args.map((a) => a.value ?? a.description).join(' ')}`);
  };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  await send('Runtime.enable');
  // Any page of the server's will do: its modules are fetched from there.
  for (let i = 0; i < 50; i++) { if ((await send('Runtime.evaluate', { expression: `location.port && document.readyState === 'complete'`, returnByValue: true })).result?.result?.value) break; await sleep(50); }
  return {
    async read(expression) {
      const { result, error } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (error || result.exceptionDetails) throw new Error(error?.message ?? result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
      return result.result.value;
    },
    close: () => { ws.close(); return fetch(`http://127.0.0.1:${port}/json/close/${webSocketDebuggerUrl.split('/').pop()}`).catch(() => {}); },
  };
}

async function measure(file) {
  const { stderr } = await run('ffmpeg', ['-hide_banner', '-nostats', '-i', file, '-af', 'ebur128=peak=true:framelog=verbose', '-f', 'null', '-'], { maxBuffer: 1 << 26 });
  const num = (re) => stderr.match(re)?.[1];
  const { stderr: v } = await run('ffmpeg', ['-hide_banner', '-nostats', '-v', 'verbose', '-i', file, '-af', 'ebur128=framelog=verbose', '-f', 'null', '-'], { maxBuffer: 1 << 26 });
  const moments = [...v.matchAll(/ M:\s*(-?[\d.]+)/g)].map((m) => Number(m[1])).filter((m) => m > -100).sort((a, b) => a - b), at = (q) => moments[Math.floor(q * (moments.length - 1))];
  await run('ffmpeg', ['-v', 'error', '-y', '-i', file, '-lavfi', 'aresample=32000,showspectrumpic=s=1400x360:scale=log:fscale=log:drange=100:legend=1', file.replace('.wav', '.png')]);
  return `${num(/I:\s+(-?[\d.]+) LUFS/)} LUFS, moments ${at(0.05)} / ${at(0.5)} / ${at(0.95)} (5, 50, 95 %), true peak ${num(/Peak:\s+(-?[\d.inf]+) dBFS/)} dB`;
}

let failed = false;
try {
  for (let i = 0; i < 60; i++) { if (await fetch(`http://127.0.0.1:${port}/json`).then(() => true, () => false)) break; await sleep(150); }
  // One tab first, so Vite has everything ready for the others.
  const first = await tab(), names = asked.length ? asked : await first.read(`import('/src/audio/testing.ts').then((m) => m.names())`);
  const queue = [...names];
  const worker = async () => {
    for (let name; (name = queue.shift());) {
      const t = await tab();
      try {
        if (name === 'live') { console.log(`live: ${await t.read(`import('/src/audio/testing.ts').then((m) => m.live())`)}`); await t.close(); continue; }
        const [scenario, seed = 5] = name.split('@');
        const { wav, share, steps, bad } = await t.read(`import('/src/audio/testing.ts').then((m) => m.listen('${scenario}', ${Number(seed)}, ${process.env.COST ? 4 : 60}))`);
        const file = join(out, `${name.replace('@', '-')}.wav`);
        writeFileSync(file, Buffer.from(wav, 'base64'));
        if (steps.length) writeFileSync(file.replace('.wav', '.steps.json'), JSON.stringify(steps));
        console.log(`${name}: ${await measure(file)}, ${bad ? `CLIPPED ${bad} samples, ` : ""}${share.toFixed(1)} % of a core`);
      } catch (e) { failed = true; console.error(`${name}: ${e.message}`); }
      await t.close();
    }
  };
  await Promise.all(Array.from({ length: process.env.COST ? 1 : 3 }, worker));
  await first.close();
} catch (e) { failed = true; console.error(e); }
close();
await server.close();
await sleep(200);
rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
process.exit(failed ? 1 : 0);
