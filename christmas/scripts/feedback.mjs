// Caden's screenshots and comments, and what became of them. A page of its own on this machine only.
// usage: node scripts/feedback.mjs                      serves http://localhost:5240, keeps everything in out/feedback
//        node scripts/feedback.mjs list [all]           what was said, with pictures, pins (x, y in 0 to 1) and the view to stand at; without `all` only what is open
//        node scripts/feedback.mjs reply ID STATUS "TEXT" [AFTER.png]     STATUS: seen, working, fixed, question, later
//        node scripts/feedback.mjs wait [SECONDS]       ends when Send is pressed (exit 0), or after so long (exit 2)
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { homedir } from 'node:os';
import { basename, extname, join } from 'node:path';
const PORT = Number(process.env.FEEDBACK_PORT ?? 5240), HERE = new URL('..', import.meta.url).pathname, DIR = process.env.FEEDBACK_DIR ?? join(HERE, 'out/feedback'), LAG = join(HERE, 'out/lag'), SHOTS = join(homedir(), 'Pictures/Screenshots');
const BOOK = join(DIR, 'items.json'), SENT = join(DIR, 'sent.json'), TYPES = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp' };
mkdirSync(join(DIR, 'img'), { recursive: true });
const read = (f, or) => { try { return JSON.parse(readFileSync(f, 'utf8')); } catch (e) { if (existsSync(f)) throw e; return or; } };
const items = () => read(BOOK, []), keep = (all) => { writeFileSync(`${BOOK}.new`, JSON.stringify(all, null, 1)); renameSync(`${BOOK}.new`, BOOK); };

/** Where the visitor stood when a picture was taken, from the walk that scripts/lag.mjs wrote down. */
function where(taken) {
  if (!taken || !existsSync(LAG)) return null;
  let best = null;
  for (const f of readdirSync(LAG).filter((n) => n.endsWith('.jsonl'))) {
    if (statSync(join(LAG, f)).mtimeMs < taken - 5000) continue;
    for (const line of readFileSync(join(LAG, f), 'utf8').split('\n')) {
      if (!line.startsWith('{"page"')) continue;
      let p; try { p = JSON.parse(line).page; } catch { continue; }
      if (!p.trail || Math.abs(p.wall - taken) > 8000) continue;
      for (const [t, x, y, z, yaw, inside, pitch = -0.05] of p.trail) { const off = Math.abs(p.wall - (p.now - t) - taken); if (off < (best?.off ?? 4000)) best = { off, x, y, z, yaw, pitch, inside: !!inside, house: p.house.replace(/ (in|out)$/, '') }; }
    }
  }
  return best && { house: best.house, inside: best.inside, at: [best.x, best.y, best.z], view: `${best.x},${best.z},${best.yaw},${best.pitch}` };
}
const timeOf = (name, file) => { const m = /(\d{4})-(\d\d)-(\d\d)[ _](\d\d)-(\d\d)-(\d\d)/.exec(name); return m ? new Date(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime() : file ? statSync(file).mtimeMs : 0; };
// Who names another house on the page keeps the spot: it is looked up again from the time.
const placed = (e) => (e.spot?.view || !e.taken ? e : { ...e, spot: { ...where(e.taken), ...e.spot } });
const sheet = (e) => `${e.id}  [${e.status}] ${e.spot?.house ?? 'no place'}${e.spot?.inside ? ' in' : ''} ${e.kinds.join(', ')}${e.big ? ' IMPORTANT' : ''}\n   ${e.text || '(no words)'}${e.pins.length ? `\n   pins: ${e.pins.map((p, i) => `${i + 1} at ${p.x.toFixed(2)},${p.y.toFixed(2)}${p.text ? ` "${p.text}"` : ''}`).join('; ')}` : ''}${e.img ? `\n   picture: ${join(DIR, 'img', e.img)}` : ''}${e.spot?.view ? `\n   view: ${e.spot.view}` : ''}${e.reply ? `\n   answered: ${e.reply}` : ''}${e.verdict ? `\n   CADEN SAYS: ${e.verdict} ${e.again ?? ''}` : ''}`;

const [, , what, ...rest] = process.argv;
if (what === 'list') { const all = items().filter((e) => rest[0] === 'all' || (e.status !== 'fixed' && e.status !== 'later') || e.verdict === 'still off'); console.log(all.map(placed).map(sheet).join('\n\n') || 'nothing'); }
else if (what === 'reply') {
  const [id, status, text = '', after] = rest, all = items(), e = all.find((o) => o.id === id);
  if (!e || !['seen', 'working', 'fixed', 'question', 'later'].includes(status)) { console.error(e ? 'STATUS: seen, working, fixed, question, later' : `no ${id}`); process.exit(1); }
  if (after) { const n = `${id}-after-${Date.now()}${extname(after)}`; copyFileSync(after, join(DIR, 'img', n)); e.after = n; }
  Object.assign(e, { status, reply: text, answered: Date.now() }); delete e.verdict; keep(all); console.log(sheet(e));
} else if (what === 'wait') {
  const from = Date.now(), long = Number(rest[0] ?? 7200) * 1000, look = () => { if ((read(SENT, {}).at ?? 0) > from) { console.log(`sent: ${read(SENT, {}).count} items`); process.exit(0); } if (Date.now() - from > long) process.exit(2); setTimeout(look, 1500); }; look();
} else serve();

function serve() {
  const page = () => readFileSync(new URL('feedback.html', import.meta.url)), body = (q, most) => new Promise((r, j) => { const p = []; let n = 0; q.on('data', (d) => { n += d.length; if (n > most) { j(new Error('too large')); q.destroy(); } else p.push(d); }); q.on('end', () => r(Buffer.concat(p))); q.on('error', j); });
  const ours = new Set([`http://localhost:${PORT}`, `http://127.0.0.1:${PORT}`]);
  const fresh = (o) => ({ id: `f${Date.now().toString(36)}${Math.floor(Math.random() * 1296).toString(36).padStart(2, '0')}`, made: Date.now(), text: '', kinds: [], pins: [], big: false, status: 'draft', ...o });
  createServer(async (q, a) => {
    const say = (code, o, type = 'application/json') => { a.writeHead(code, { 'Content-Type': type, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' }); a.end(type === 'application/json' ? JSON.stringify(o) : o); };
    try {
      // Only this page on this machine: no other site may ask through the browser.
      if (!ours.has(`http://${q.headers.host}`) || (q.headers.origin && !ours.has(q.headers.origin))) return say(403, {});
      const u = new URL(q.url, 'http://localhost'), [, part, id] = u.pathname.split('/').map(decodeURIComponent);
      if (q.method === 'GET' && !part) return say(200, page(), 'text/html; charset=utf-8');
      if (q.method === 'GET' && part === 'items') return say(200, { items: items(), sent: read(SENT, {}).at ?? 0 });
      if (q.method === 'GET' && (part === 'img' || part === 'shot')) { const f = join(part === 'img' ? join(DIR, 'img') : SHOTS, basename(id ?? '')), type = TYPES[extname(f).toLowerCase()]; return type && existsSync(f) ? say(200, readFileSync(f), type) : say(404, {}); }
      if (q.method === 'GET' && part === 'recent') {
        const used = new Set(items().map((e) => e.from)), since = Date.now() - Number(u.searchParams.get('hours') ?? 12) * 36e5;
        return say(200, existsSync(SHOTS) ? readdirSync(SHOTS).filter((n) => TYPES[extname(n).toLowerCase()]).map((n) => ({ name: n, at: timeOf(n, join(SHOTS, n)), used: used.has(n) })).filter((o) => o.at > since).sort((x, y) => y.at - x.at).slice(0, 80) : []);
      }
      if (q.method === 'POST' && part === 'shot') { const n = basename(id ?? ''), f = join(SHOTS, n); if (!TYPES[extname(n).toLowerCase()] || !existsSync(f)) return say(404, {}); const taken = timeOf(n, f), e = fresh({ from: n, taken, spot: where(taken) }); e.img = e.id + extname(n).toLowerCase(); copyFileSync(f, join(DIR, 'img', e.img)); keep([...items(), e]); return say(200, e); }
      if (q.method === 'POST' && part === 'image') { const type = Object.entries(TYPES).find(([, t]) => t === q.headers['content-type']); if (!type) return say(415, {}); const data = await body(q, 4e7), name = u.searchParams.get('name') ?? '', taken = timeOf(name) || Number(u.searchParams.get('taken')) || 0, e = fresh({ from: name, taken, spot: where(taken) }); e.img = e.id + type[0]; writeFileSync(join(DIR, 'img', e.img), data); keep([...items(), e]); return say(200, e); }
      if (q.method === 'POST' && part === 'note') { const e = fresh({}); keep([...items(), e]); return say(200, e); }
      if (q.method === 'POST' && part === 'item') {
        const o = JSON.parse(await body(q, 1e6)), all = items(), e = all.find((x) => x.id === id); if (!e) return say(404, {});
        for (const k of ['text', 'kinds', 'pins', 'big', 'verdict', 'again']) if (k in o) e[k] = o[k];
        if ('house' in o) e.spot = o.house ? { ...(e.spot?.house === o.house ? e.spot : {}), house: o.house } : null;
        keep(all); return say(200, e);
      }
      if (q.method === 'POST' && part === 'remove') { const all = items(), e = all.find((x) => x.id === id); if (e) { writeFileSync(join(DIR, `removed-${id}.json`), JSON.stringify(e)); keep(all.filter((x) => x !== e)); } return say(200, {}); }
      if (q.method === 'POST' && part === 'send') { const all = items(); let count = 0; for (const e of all) if (e.status === 'draft' || e.verdict === 'still off') { count++; if (e.status === 'draft') e.status = 'sent'; } keep(all); writeFileSync(SENT, JSON.stringify({ at: Date.now(), count })); return say(200, { count }); }
      say(404, {});
    } catch (e) { console.error(e); if (!a.headersSent) say(500, { error: String(e) }); }
  }).listen(PORT, '127.0.0.1', () => console.log(`http://localhost:${PORT}`));
}
