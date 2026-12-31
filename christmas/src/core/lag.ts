/** One frame that came late, and what the page was doing in it. Milliseconds; `cost` by part, on the processor. */
interface Late { at: number; gap: number; pos: number[]; yaw: number; house: string; inside: number; look: string; lamp: boolean; dark: boolean; meshes: number; more: number; cost: Record<string, number>; since: string; card: number; made: string; pitch: number; heap?: number }

/** Where the notes go: scripts/lag.mjs listens there. If nobody does, nothing happens. */
const TO = 'http://127.0.0.1:5239/';
/** Milliseconds from which a frame counts as late: at sixty a second one has been left out. */
const LATE = 25;

/**
 * Takes down every late frame of a walk, for whoever looks for the cause afterwards. Only for the page as it is worked on, never in what is published. It measures how long each part of the page kept the processor;
 * a gap for which none of them accounts belongs to the card, the browser or the machine. How long the card had to do with a picture is known by when it says it is done.
 * K leaves a mark: here, just now. O shows and hides a small sign with where one is, how long pictures take, and what the last late one waited for.
 */
export function watchLag(page: { walker: any; scene: any; sound: any; device: GPUDevice; look: () => string; where: (x: number, z: number) => string; ready: () => boolean }): (now: number) => void {
  const { walker, scene, sound, device } = page, cost: Record<string, number> = {}, began = new Date().toISOString();
  const time = (o: any, k: string, name = k) => { const f = o?.[k]; if (typeof f !== 'function') return; o[k] = function (this: unknown, ...a: unknown[]) { const t = performance.now(); try { return f.apply(this, a); } finally { cost[name] = (cost[name] ?? 0) + performance.now() - t; } }; };
  time(scene, 'render', 'all'); time(sound, 'update', 'sound'); time(sound, 'deed', 'sound.deed'); time(walker, 'update', 'walker'); time(scene, 'reflect'); time(scene.pipeline, 'render', 'draw'); time(scene.optics, 'expose');
  for (const k of ['solids', 'trees', 'bulbs', 'moving', 'prints']) time(scene[k], 'follow', k);
  time(scene.land, 'follow', 'land'); time(scene.deeds, 'update', 'deeds');
  // What is made anew for the card in the middle of a walk: shaders and pictures are the usual suspects.
  let made: Record<string, number> = {};
  for (const [k, name] of [['createRenderPipeline', 'shader'], ['createRenderPipelineAsync', 'shader (aside)'], ['createComputePipeline', 'compute'], ['createTexture', 'picture'], ['createBuffer', 'buffer']] as const) {
    const f = (device as any)[k]; if (typeof f !== 'function') continue;
    (device as any)[k] = function (this: unknown, ...a: unknown[]) { made[name] = (made[name] ?? 0) + 1; const t = performance.now(); try { return f.apply(device, a); } finally { cost[name] = (cost[name] ?? 0) + performance.now() - t; } };
  }
  for (const k of ['writeTexture', 'writeBuffer', 'submit'] as const) { const q = device.queue as any, f = q[k]; q[k] = function (...a: any[]) { const t = performance.now(); try { return f.apply(q, a); } finally { cost[k] = (cost[k] ?? 0) + performance.now() - t; } }; }
  // What the frame before did: it is that one's work a late frame has waited for.
  let before: { cost: Record<string, number>; more: number; made: string; card: { ms: number; asked: number } } = { cost: {}, more: 0, made: '', card: { ms: 0, asked: 0 } };
  let last = 0, shown = 0, since = 'start', sinceAt = 0, late: Late[] = [], marks: { at: number; pos: number[]; house: string }[] = [], tasks: number[][] = [], gaps: number[] = [], sent = 0, was = '', trail: number[][] = [], trod = 0, cards: number[] = [];
  const round = (x: number, n = 1) => Math.round(x * 10 ** n) / 10 ** n, spot = () => walker.position.toArray().map((x: number) => round(x));
  const happened = (what: string) => { since = what; sinceAt = performance.now(); };
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) tasks.push([round(e.startTime), round(e.duration)]); }).observe({ entryTypes: ['longtask'] }); } catch { /* Not every browser tells. */ }
  const deed = scene.onDeed; scene.onDeed = (h: string, n: string) => { happened(`${h}/${n}`); deed(h, n); };
  addEventListener('keydown', (e) => { if (!e.repeat) { if (e.code === 'KeyK') { count++; marks.push({ at: round(performance.now()), pos: spot(), house: was }); } else if (e.code === 'KeyO') show(); else if (!/^(Key[WASD]|Shift)/.test(e.code)) happened(e.code); } });
  // The sign: nothing of it is there until O is pressed.
  let board: { box: HTMLElement; text: HTMLElement; g: CanvasRenderingContext2D } | null = null, drawn = 0, worst = '';
  const line = new Float32Array(180); let head = 0;
  const show = () => {
    if (board) { board.box.remove(); board = null; return; }
    const box = document.createElement('div'), text = document.createElement('div'), c = document.createElement('canvas');
    box.style.cssText = 'position:fixed;left:12px;top:12px;padding:8px 10px;background:#000b;color:#ddd;font:12px/1.5 ui-monospace,monospace;pointer-events:none;white-space:pre;z-index:9'; c.width = 180; c.height = 40; c.style.display = 'block';
    box.append(text, c); document.body.append(box); board = { box, text, g: c.getContext('2d')! };
  };
  const sign = (now: number, gap: number, house: string) => {
    line[head = (head + 1) % line.length] = gap;
    if (gap > LATE && last) worst = `${Math.round(gap)} ms, ${house}, ${since}`;
    if (!board || now - drawn < 200) return;
    drawn = now;
    const s = [...line].filter(Boolean).sort((a, b) => a - b), { g } = board;
    board.text.textContent = `${house}  ${spot().join(' ')}  ${Math.round((walker.yaw * 180) / Math.PI)} deg\n${(1000 / (s[s.length >> 1] || 16.7)).toFixed(0)} fps   card ${before.card.ms.toFixed(1)} ms   worst of 3 s ${Math.round(s.at(-1) ?? 0)} ms\nlast late: ${worst || 'none'}\nK marks a spot (${count})`;
    g.clearRect(0, 0, 180, 40);
    for (let i = 0; i < 180; i++) { const v = line[(head + 1 + i) % 180]; g.fillStyle = v > 60 ? '#f55' : v > LATE ? '#fb4' : '#6a6'; g.fillRect(i, 40 - Math.min(40, v * 0.6), 1, 40); }
  };
  let count = 0;
  const send = (body: unknown) => { void fetch(TO, { method: 'POST', mode: 'no-cors', body: JSON.stringify(body), keepalive: true }).catch(() => {}); };
  send({ began, agent: navigator.userAgent, size: [innerWidth, innerHeight, devicePixelRatio] });
  return (now) => {
    const gap = now - last, first = !last; last = now;
    let meshes = 0; for (const o of scene.solids.things) if (o.mesh.visible) meshes++;
    const house = page.where(walker.position.x, walker.position.z) + (scene.indoors(walker.position) ? ' in' : ' out');
    if (house !== was) { happened(`${was || 'nowhere'} > ${house}`); was = house; }
    if (!first && !document.hidden) {
      gaps.push(gap);
      if (gap > LATE) late.push({ at: round(now), gap: round(gap), pos: spot(), yaw: round(walker.yaw, 2), pitch: round(walker.pitch, 2), house, inside: round(scene.inside, 2), look: page.look(), lamp: scene.lamp, dark: scene.power.dark, meshes, more: before.more, card: round(before.card.ms || (before.card.asked ? performance.now() - before.card.asked : 0)), made: before.made, since: `${since} +${round((now - sinceAt) / 1000)} s`,
        cost: Object.fromEntries(Object.entries(before.cost).filter(([, v]) => v > 0.8).map(([k, v]) => [k, round(v)])), heap: Math.round(((performance as any).memory?.usedJSHeapSize ?? 0) / 1e6) || undefined });
    }
    const asked = performance.now(), card = { ms: 0, asked };
    void device.queue.onSubmittedWorkDone().then(() => { card.ms = performance.now() - asked; cards.push(card.ms); }, () => {});
    before = { cost: { ...cost }, more: meshes - shown, made: Object.entries(made).map(([k, v]) => `${v} ${k}`).join(', '), card }; made = {};
    if (now - trod > 250) { trod = now; trail.push([Math.round(now), ...spot(), round(walker.yaw, 2), scene.indoors(walker.position) ? 1 : 0, round(walker.pitch, 2)]); }
    sign(now, gap, house);
    shown = meshes; for (const k in cost) cost[k] = 0;
    if (now - sent < 2000) return;
    sent = now;
    const s = gaps.sort((a, b) => a - b), at = (q: number) => round(s[Math.min(s.length - 1, Math.floor(s.length * q))] ?? 0);
    if (s.length) send({ began, wall: Date.now(), now: round(now), frames: s.length, median: at(0.5), p95: at(0.95), worst: at(1), pos: spot(), house, ready: page.ready(), late, marks, tasks, trail, card: round(cards.sort((a, b) => a - b)[cards.length >> 1] ?? 0) });
    gaps = []; late = []; marks = []; tasks = []; trail = []; cards = [];
  };
}
