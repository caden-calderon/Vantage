// Takes down what src/core/lag.ts finds while somebody plays, with the card's clock and heat beside it; and reads it back.
// usage: node scripts/lag.mjs            listens (the dev page sends by itself), writes out/lag/DAY-TIME.jsonl
//        node scripts/lag.mjs report [FILE]     which places, which houses, what was going on; without FILE the last one
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, readdirSync } from 'node:fs';
import { createServer } from 'node:http';
const DIR = new URL('../out/lag/', import.meta.url).pathname;
mkdirSync(DIR, { recursive: true });
if (process.argv[2] === 'report') report(process.argv[3] ?? DIR + readdirSync(DIR).filter((f) => f.endsWith('.jsonl')).sort().at(-1));
else listen();

function listen() {
  const file = `${DIR}${new Date().toLocaleString('sv').replace(/[: ]/g, '-')}.jsonl`, put = (o) => appendFileSync(file, JSON.stringify(o) + '\n');
  createServer((q, a) => {
    const parts = []; let size = 0;
    q.on('data', (d) => { if ((size += d.length) < 4e6) parts.push(d); });
    q.on('end', () => { try { if (q.method === 'POST') put({ page: JSON.parse(Buffer.concat(parts).toString()) }); } catch (e) { console.error(String(e)); } a.writeHead(204, { 'Access-Control-Allow-Origin': '*' }).end(); });
  }).listen(5239, '127.0.0.1', () => console.log(`listening, ${file}`));
  const smi = spawn('nvidia-smi', ['--query-gpu=clocks.gr,utilization.gpu,temperature.gpu,power.draw,memory.used,clocks_throttle_reasons.active', '--format=csv,noheader,nounits', '-lms', '1000'], { stdio: ['ignore', 'pipe', 'ignore'] });
  smi.stdout.on('data', (d) => { for (const l of String(d).trim().split('\n')) { const [mhz, used, heat, watts, mb, why] = l.split(', '); put({ wall: Date.now(), card: { mhz: +mhz, used: +used, heat: +heat, watts: +watts, mb: +mb, why } }); } });
  for (const e of ['SIGINT', 'SIGTERM']) process.on(e, () => { smi.kill(); process.exit(0); });
}

function report(file) {
  const all = readFileSync(file, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), pages = all.flatMap((o) => (o.page?.frames ? [o.page] : [])), cards = all.filter((o) => o.card);
  // While the houses still arrive, and for some seconds after, the page is at work by design; what counts is the walk.
  const ready = new Map(); for (const p of pages) if (p.ready && !ready.has(p.began)) ready.set(p.began, p.now + 8000);
  const card = (wall) => cards.reduce((a, b) => (Math.abs(b.wall - wall) < Math.abs(a.wall - wall) ? b : a), cards[0])?.card ?? {};
  const whole = pages.flatMap((p) => p.late.map((l) => ({ ...l, loading: !(l.at > (ready.get(p.began) ?? Infinity)), tasks: p.tasks.filter(([t, d]) => t + d > l.at - l.gap - 5 && t < l.at + 5), pic: l.card, card: card(p.wall - (p.now - l.at)) }))), frames = pages.reduce((n, p) => n + p.frames, 0);
  const loading = whole.filter((l) => l.loading), rest = whole.filter((l) => !l.loading);
  // A window that is behind another gets one frame a second from the browser: about 1000 ms again and again, and nothing wrong.
  const hidden = new Set(rest.filter((l, i) => l.gap > 900 && l.gap < 1100 && [rest[i - 1], rest[i + 1]].some((o) => o && o.gap > 900 && o.gap < 1100 && Math.abs(o.at - l.at) < 1300))), late = rest.filter((l) => !hidden.has(l));
  const sum = (o) => Object.entries(o).filter(([k]) => k !== 'all').sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${k} ${v}`).join(', ');
  console.log(`${file}\n${frames} frames, ${late.length} late (over 25 ms), ${late.filter((l) => l.gap > 60).length} over 60 ms, worst ${Math.max(0, ...late.map((l) => l.gap))} ms\nwhile loading, not counted below: ${loading.length} late, worst ${Math.max(0, ...loading.map((l) => l.gap))} ms\nwindow in the background, not counted: ${hidden.size}`);
  const by = (title, key) => { const m = new Map(); for (const l of late) { const k = key(l); (m.get(k) ?? m.set(k, []).get(k)).push(l.gap); } console.log(`\n${title}`); for (const [k, v] of [...m].sort((a, b) => b[1].reduce((x, y) => x + y) - a[1].reduce((x, y) => x + y)).slice(0, 14)) console.log(`  ${k}: ${v.length} late, worst ${Math.max(...v)} ms`); };
  by('By place', (l) => l.house); by('Since', (l) => l.since.replace(/ \+.*/, ''));
  by('Where the time went', (l) => (/shader/.test(l.made) ? 'a shader built in the middle of the walk' : (l.cost.all ?? 0) + (l.cost.sound ?? 0) > l.gap * 0.5 ? `processor, the page: ${Object.entries(l.cost).filter(([k]) => k !== 'all').sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'elsewhere in render'}` : l.tasks.length ? 'processor, something else in the page (decoding, clearing up)' : l.pic > l.gap * 0.6 ? `the card, busy with the picture (${l.card.mhz < 1200 ? 'clock low' : 'clock up'})` : `the browser or the machine (${l.card.mhz < 1200 ? 'clock low' : 'clock up'})`));
  console.log('\nThe worst'); for (const l of [...late].sort((a, b) => b.gap - a.gap).slice(0, 25)) console.log(`  ${l.gap} ms  ${l.house} [${l.pos}] in ${l.inside}  ${l.since}  meshes ${l.more > 0 ? '+' : ''}${l.more}  page ${l.cost.all ?? 0} (${sum(l.cost)})  card ${l.pic} ms  tasks ${l.tasks.map((t) => t[1]).join(' ') || '-'}  ${l.made ? `made ${l.made}  ` : ''}view ${l.pos[0]},${l.pos[2]},${l.yaw},${l.pitch}  ${l.card.mhz} MHz ${l.card.heat} C ${l.lamp ? 'lamp ' : ''}${l.dark ? 'dark' : ''}`);
  const marks = pages.flatMap((p) => p.marks); console.log(`\nMarks (K): ${marks.length}`);
  for (const m of marks) { const near = late.filter((l) => m.at - l.at < 12000 && m.at - l.at > -500).sort((a, b) => b.gap - a.gap).slice(0, 4); console.log(`  ${m.house} [${m.pos}]: ${near.map((l) => `${l.gap} ms ${((m.at - l.at) / 1000).toFixed(1)} s before (${l.since})`).join('; ') || 'no late frame in the 12 s before'}`); }
  const map = file.replace(/\.jsonl$/, '.png'), r = spawnSync('uv', ['run', '-q', '--with', 'pillow', 'python', new URL('lag_map.py', import.meta.url).pathname, file, map], { encoding: 'utf8' });
  console.log(r.status ? r.stderr : `\nMap: ${map}`);
}
