// How easily a body gets about indoors: the page's own walker on the page's own solids, steered by somebody careless who holds W and looks roughly where to go.
// usage: node scripts/body.mjs [TRIPS] [SEED] [SLOPPY]     SLOPPY 2 looks twice as wrongly and at farther places. Says for each house how much longer a trip takes than its way is long, how often one is stuck, and where
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createServer } from 'vite';

const none = () => {};
Object.assign(globalThis, { document: { addEventListener: none, pointerLockElement: null }, window: { addEventListener: none }, matchMedia: () => ({ matches: false, addEventListener: none }) });
const [, , trips = '80', seed = '1', sloppy = '1'] = process.argv;
const server = await createServer({ server: { middlewareMode: true, hmr: false, ws: false, watch: null }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { Obstacles } = await server.ssrLoadModule('/src/world/obstacles.ts'), { Floors } = await server.ssrLoadModule('/src/world/floors.ts'), { Walker } = await server.ssrLoadModule('/src/core/walker.ts'), { PerspectiveCamera, Vector3 } = await server.ssrLoadModule('three/webgpu');
const raw = gunzipSync(readFileSync(new URL('../public/world/world.crate', import.meta.url))), head = JSON.parse(raw.subarray(4, 4 + raw.readUInt32LE(0)).toString())[''];
const floors = new Floors(head.floors, head.lots), blocks = new Obstacles(head.solids);
const { Headroom } = await server.ssrLoadModule('/src/world/headroom.ts'), { openCrate } = await server.ssrLoadModule('/src/world/crate.ts');
globalThis.fetch = async () => new Response(readFileSync(new URL('../public/world/world.crate', import.meta.url)));
const rooms = new Headroom({ head, crate: await openCrate('world') });
const ground = { height: (x, z, y) => floors.at(x, z, y)?.y ?? 0, confine: (p) => { for (let k = 0; k < 3; k++) { blocks.confine(p, floors.indoors(p.x, p.z) ? 1 : 0); if (!rooms.clear(p)) break; } }, clear: (p) => { blocks.clear(p); rooms.clear(p); } };
let s = Number(seed) * 7919; const dice = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
const K = 0.08, probe = new Vector3();
/** Whether a body stands freely there. */
const free = (x, z) => { if (!floors.indoors(x, z)) return false; ground.confine(probe.set(x, floors.at(x, z).y, z)); return Math.hypot(probe.x - x, probe.z - z) < 0.01; };
for (const [name, lot] of head.insides) {
  const l = head.lots[lot], n = Math.ceil(24 / K), at = (i, j) => [l.x - 12 + i * K, l.z - 12 + j * K], open = new Uint8Array(n * n), high = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { open[i * n + j] = free(...at(i, j)) ? 1 : 0; high[i * n + j] = floors.at(...at(i, j))?.y ?? -99; }
  // From the front door inward: only what can be reached. Over a wall the floor above answers, and up there the wall is no obstacle: so never from one floor to another but by steps.
  const flood = (from) => { const far = new Int32Array(n * n).fill(-1), line = [from]; far[from] = 0; for (let k = 0; k < line.length; k++) for (const d of [1, -1, n, -n, n + 1, n - 1, -n + 1, -n - 1]) { const q = line[k] + d; if (open[q] && far[q] < 0 && Math.abs(high[q] - high[line[k]]) < 0.5) { far[q] = far[line[k]] + 1; line.push(q); } } return { far, line }; };
  /** Whether nothing is between: a place is not reached through the wall it lies behind. */
  const seen = (p, [x, z]) => { for (let u = 0.1; u < 1; u += 0.1) { const k = Math.round((p.x + (x - p.x) * u - l.x + 12) / K) * n + Math.round((p.z + (z - p.z) * u - l.z + 12) / K); if (!open[k] || Math.abs(high[k] - p.y) > 0.7) return false; } return true; };
  let best = { line: [] };
  for (let k = 0; k < n * n; k += 97) if (open[k] && !(best.far?.[k] >= 0)) { const f = flood(k); if (f.line.length > best.line.length) best = f; }
  let time = 0, way = 0, stuck = 0, slow = 0, failed = 0, ticks = 0, deep = 0; const spots = new Map();
  for (let trip = 0; trip < Number(trips); trip++) {
    const a = best.line[Math.floor(dice() * best.line.length)], b = best.line[Math.floor(dice() * best.line.length)], { far } = flood(b), route = [];
    for (let k = a, c = 0; far[k] > 0; c++) { k = [1, -1, n, -n, n + 1, n - 1, -n + 1, -n - 1].map((d) => k + d).reduce((x, y) => (far[y] >= 0 && far[y] < far[x] ? y : x), k); if (c % Math.round(11 * sloppy) === 0 && c || far[k] === 0) route.push(at(Math.floor(k / n), k % n)); }
    if (route.length < 3) continue;
    const w = new Walker(new PerspectiveCamera(), ground, { addEventListener: none }), [x0, z0] = at(Math.floor(a / n), a % n);
    w.place(x0, z0, Math.atan2(x0 - route[0][0], z0 - route[0][1]), 0);
    let long = 0, t = 0, still = 0, off = 0, px = x0, pz = z0; for (const [x, z] of route) { long += Math.hypot(x - px, z - pz); px = x; pz = z; }
    for (; t < long * 4 + 8 && route.length; t += 1 / 60) {
      if (ticks++ % 40 === 0) off = (dice() - 0.5) * 0.5 * sloppy;
      const p = w.position; const near = () => Math.hypot(route[0][0] - p.x, route[0][1] - p.z);
      // On to the next one as soon as it can be seen: nobody walks at a wall because what they want is behind it.
      while (route.length && near() < 0.55 && seen(p, route[0]) && (near() < 0.25 || !route[1] || seen(p, route[1]))) route.shift();
      if (!route.length) break;
      const want = Math.atan2(p.x - route[0][0], p.z - route[0][1]) + off, turn = Math.atan2(Math.sin(want - w.yaw), Math.cos(want - w.yaw));
      w.yaw += Math.max(-0.05, Math.min(0.05, turn * 0.12));
      w.update(1 / 60, { ahead: 1, right: 0, brisk: false });
      const v = Math.hypot(w.velocity.x, w.velocity.z); ground.confine(probe.copy(w.position)); deep = Math.max(deep, Math.hypot(probe.x - w.position.x, probe.z - w.position.z));
      if (t > 0.8 && v < 0.45) slow++;
      still = t > 0.8 && v < 0.15 ? still + 1 : 0;
      if (still === 30) { stuck++; const c = Math.cos(l.yaw), q = Math.sin(l.yaw), dx = p.x - l.x, dz = p.z - l.z, key = `${(Math.round((dx * c - dz * q) * 2) / 2).toFixed(1)},${(Math.round(-(dx * q + dz * c) * 2) / 2).toFixed(1)}`; spots.set(key, (spots.get(key) ?? 0) + 1); }
    }
    if (route.length) failed++; time += t; way += long;
  }
  console.log(`${name}: ${(best.line.length * K * K).toFixed(1)} m2 to stand in; ${way.toFixed(0)} m in ${time.toFixed(0)} s, ${(way / time).toFixed(2)} m/s; slowed ${((slow / 60 / time) * 100).toFixed(0)}% of the time; stuck ${stuck} times (${((stuck / way) * 100).toFixed(1)} in 100 m), gave up ${failed}; never deeper in anything than ${(deep * 1000).toFixed(0)} mm; worst at (kit x,y) ${[...spots].sort((x, y) => y[1] - x[1]).slice(0, 5).map(([k, v]) => `${k} x${v}`).join('; ')}`);
}
await server.close(); process.exit(0);
