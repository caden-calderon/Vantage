// Where can a visitor's eyes be, pressed against everything there is? Writes out/heads.json for tools/heads.py, which says what they would see into. usage: node scripts/heads.mjs && uv run tools/heads.py
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createServer } from 'vite';
const server = await createServer({ server: { middlewareMode: true, hmr: false, ws: false, watch: null }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { Obstacles } = await server.ssrLoadModule('/src/world/obstacles.ts'), { Floors } = await server.ssrLoadModule('/src/world/floors.ts'), { Headroom } = await server.ssrLoadModule('/src/world/headroom.ts'), { openCrate } = await server.ssrLoadModule('/src/world/crate.ts'), { Vector3 } = await server.ssrLoadModule('three/webgpu');
const raw = gunzipSync(readFileSync(new URL('../public/world/world.crate', import.meta.url))), head = JSON.parse(raw.subarray(4, 4 + raw.readUInt32LE(0)).toString())[''];
globalThis.fetch = async () => new Response(readFileSync(new URL('../public/world/world.crate', import.meta.url)));
const floors = new Floors(head.floors, head.lots), blocks = new Obstacles(head.solids), rooms = new Headroom({ head, crate: await openCrate('world') }), out = {};
const confine = (p, slim) => { for (let k = 0; k < 3; k++) { blocks.confine(p, slim); if (!rooms.clear(p)) break; } };
const GRID = 0.08, AHEAD = 0.11, ASIDE = 0.05;
for (const lot of head.lots) {
  const c = Math.cos(lot.yaw), s = Math.sin(lot.yaw), seen = new Set(), eyes = [];
  for (const up of [0.6, 3.4]) for (let x = -13; x <= 13; x += GRID) for (let y = -4; y <= 11; y += GRID) {
    const X = lot.x + x * c - y * s, Z = lot.z - x * s - y * c, f = floors.at(X, Z, lot.y + up), inside = !!f && f.kind !== 'snow';
    if (up > 1 && !(f && f.y > lot.y + 1)) continue;
    const feet = f ? f.y : lot.y + 0.12, p = new Vector3(X, feet, Z);
    confine(p, inside ? 1 : 0);
    // Only where one is pushed against something, and only a place one can really be.
    const push = Math.hypot(p.x - X, p.z - Z); if (push < 0.005 || push > 0.12) continue;
    const q = p.clone(); confine(q, inside ? 1 : 0); if (q.distanceTo(p) > 1e-3) continue;
    const key = `${Math.round(p.x / 0.05)},${Math.round(p.z / 0.05)},${Math.round(feet * 4)}`; if (seen.has(key)) continue; seen.add(key);
    // Looking at what is in the way.
    const dx = (X - p.x) / push, dz = (Z - p.z) / push, e = new Vector3(p.x + dx * AHEAD - dz * ASIDE, feet, p.z + dz * AHEAD + dx * ASIDE);
    blocks.clear(e); rooms.clear(e);
    const u = e.x - lot.x, v = e.z - lot.z;
    eyes.push([u * c - v * s, -(u * s + v * c), feet - lot.y + 1.62, inside ? 1 : 0].map((n) => +n.toFixed(3)));
  }
  out[lot.name] = eyes;
}
writeFileSync(new URL('../out/heads.json', import.meta.url), JSON.stringify(out)); console.log(Object.entries(out).map(([k, v]) => `${k} ${v.length}`).join(', ')); await server.close(); process.exit(0);
