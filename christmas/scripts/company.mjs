// The second line of prints in the woods (src/world/company.ts), tried without a page: does it stay behind, out of sight, and stop? usage: node scripts/company.mjs
import { createServer } from 'vite';
const s = await createServer({ server: { middlewareMode: true, hmr: false, ws: false, watch: null }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { Company } = await s.ssrLoadModule('/src/world/company.ts');
const walk = (name, metres, looksBack, heart = () => 1) => {
  const feet = []; let seen = 0, near = 1e9, x = 0, z = 0; const c = new Company((f) => { feet.push(f); const ex = f.x - x, ez = f.z - z; near = Math.min(near, Math.hypot(ex, ez)); if ((ex * ahead.x + ez * ahead.z) > 0) seen++; });
  let ahead = { x: 0, z: -1 };
  for (let i = 0, d = 0; d < metres; i++, d += 0.7) {
    const bend = 0.35 * Math.sin(d * 0.08), h = bend; x -= Math.sin(h) * 0.7; z -= Math.cos(h) * 0.7;
    const back = looksBack(d); ahead = { x: (back ? 1 : -1) * Math.sin(h), z: (back ? 1 : -1) * Math.cos(h) };
    const side = i % 2 ? 0.1 : -0.1; c.step({ x: x + Math.cos(h) * side, z: z - Math.sin(h) * side, heading: h, left: i % 2 === 0 }, heart(d));
    for (let k = 0; k < 30; k++) c.update({ x, y: 1.6, z }, { x: ahead.x, y: 0, z: ahead.z });
  }
  const [a, b] = feet.slice(-2);
  console.log(`${name}: ${feet.length} feet, nearest ${near.toFixed(1)} m, ${seen} set in view${feet.length > 1 ? `, last two ${Math.hypot(a.x - b.x, a.z - b.z).toFixed(2)} m apart` : ''}`);
  return feet.length;
};
let ok = walk('straight on, never turning', 120, () => false) > 40;
ok = walk('looks back from 40 to 60 m', 120, (d) => d > 40 && d < 60) > 40 && ok;
ok = walk('only 20 m into the heart', 60, () => false, (d) => (d < 20 ? 1 : 0)) === 0 && ok;
ok = walk('on the street', 120, () => false, () => 0) === 0 && ok;
await s.close(); console.log(ok ? 'as meant' : 'NOT as meant'); process.exit(ok ? 0 : 1);
