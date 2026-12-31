// Up the grandmother's stairs and down again with the page's own walker, holding W: does one get there, and how fast? usage: node scripts/stairs.mjs
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createServer } from 'vite';
const none = () => {};
Object.assign(globalThis, { document: { addEventListener: none, pointerLockElement: null }, window: { addEventListener: none }, matchMedia: () => ({ matches: false, addEventListener: none }) });
const server = await createServer({ server: { middlewareMode: true, hmr: false, ws: false, watch: null }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { Obstacles } = await server.ssrLoadModule('/src/world/obstacles.ts'), { Floors } = await server.ssrLoadModule('/src/world/floors.ts'), { Walker } = await server.ssrLoadModule('/src/core/walker.ts'), { PerspectiveCamera } = await server.ssrLoadModule('three/webgpu');
const raw = gunzipSync(readFileSync(new URL('../public/world/world.crate', import.meta.url))), head = JSON.parse(raw.subarray(4, 4 + raw.readUInt32LE(0)).toString())[''];
const { Headroom } = await server.ssrLoadModule('/src/world/headroom.ts'), { openCrate } = await server.ssrLoadModule('/src/world/crate.ts');
globalThis.fetch = async () => new Response(readFileSync(new URL('../public/world/world.crate', import.meta.url)));
const rooms = new Headroom({ head, crate: await openCrate('world') }), floors = new Floors(head.floors, head.lots), blocks = new Obstacles(head.solids), ground = { height: (x, z, y) => floors.at(x, z, y)?.y ?? 0, confine: (p) => { for (let k = 0; k < 3; k++) { blocks.confine(p, 1); if (!rooms.clear(p)) break; } }, clear: (p) => { blocks.clear(p); rooms.clear(p); } };
const lot = head.lots.find((l) => l.name === 'grandmother'), c = Math.cos(lot.yaw), s = Math.sin(lot.yaw), at = (x, y) => [lot.x + x * c - y * s, lot.z - x * s - y * c], back = (p) => { const dx = p.x - lot.x, dz = p.z - lot.z; return [dx * c - dz * s, -(dx * s + dz * c)].map((v) => v.toFixed(2)).join(','); };
let ok = true;
// Kit x, y: the foot of the stairs, their head, into the girls' room, the boys', and back down to the door.
for (const [name, way, from] of [['up and to the left', [[0.5, 1.2], [0.52, 3.0], [0.52, 4.75], [-1.2, 4.75]], undefined], ['up and to the right', [[0.5, 1.2], [0.52, 3.0], [0.52, 4.75], [2.2, 4.75]], undefined], ['down again', [[0.52, 4.75], [0.52, 3.0], [0.5, 1.2], [0, 0.5]], lot.y + 3.18]]) {
  const w = new Walker(new PerspectiveCamera(), ground, { addEventListener: none }), start = at(...way[0]), route = way.slice(1).map((q) => at(...q));
  w.place(...start, 0, 0, from); let t = 0, still = 0, high = w.position.y;
  for (; t < 40 && route.length; t += 1 / 60) { const p = w.position; if (Math.hypot(route[0][0] - p.x, route[0][1] - p.z) < 0.35) { route.shift(); if (!route.length) break; } w.yaw = Math.atan2(p.x - route[0][0], p.z - route[0][1]); w.update(1 / 60, { ahead: 1, right: 0, brisk: false }); if (Math.hypot(w.velocity.x, w.velocity.z) < 0.1 && t > 1) still++; high = Math.max(high, p.y); }
  console.log(`${name}: ${route.length ? `STUCK at kit ${back(w.position)}, ${(w.position.y - lot.y).toFixed(2)} m up` : `there in ${t.toFixed(1)} s`}, ends ${(w.position.y - lot.y).toFixed(2)} m up, stood still ${(still / 60).toFixed(1)} s`); ok &&= !route.length;
}
await server.close(); process.exit(ok ? 0 : 1);
