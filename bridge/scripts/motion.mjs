// Lives through a scripted movement without drawing it and writes what the head and the view did, sixty times a second.
// usage: node scripts/motion.mjs OUT.json [LOOK [X,Z,YAW,PITCH]] ; each movement of src/core/moves.ts becomes one table of numbers.
import { writeFileSync } from 'node:fs';
import { createServer } from 'vite';

const [, , out, look = 'eyes', where = '-0.35,47,0,0.13'] = process.argv;
Object.assign(globalThis, { self: globalThis, document: new EventTarget(), window: new EventTarget(), matchMedia: () => Object.assign(new EventTarget(), { matches: process.env.CALM === '1' }) });
const vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
try {
  const { Walker } = await vite.ssrLoadModule('/src/core/walker.ts');
  const { MOVES } = await vite.ssrLoadModule('/src/core/moves.ts');
  const { deckHeight, HALF_WIDTH, WRAP } = await vite.ssrLoadModule('/src/scenes/bridge/layout.ts');
  const { sight } = await vite.ssrLoadModule('/src/scenes/bridge/sight.ts');
  const { PerspectiveCamera, Vector3 } = await vite.ssrLoadModule('three/webgpu');
  const ground = { height: (_x, z) => deckHeight(z), confine: (p) => { p.x = Math.max(-HALF_WIDTH + 0.35, Math.min(HALF_WIDTH - 0.35, p.x)); }, wrap: (p) => { if (Math.abs(p.z) > WRAP / 2) p.z -= Math.sign(p.z) * WRAP; }, sight };
  const [x, z, yaw, pitch] = where.split(',').map(Number), dt = 1 / 60, all = {};
  for (const [name, move] of Object.entries(MOVES)) {
    const camera = new PerspectiveCamera(62, 16 / 9, 0.08, 400), w = new Walker(camera, ground, new EventTarget()), rows = [];
    w.look = look;
    let landed = 0;
    w.onStep = () => { landed = 1; };
    w.place(x, z, yaw, pitch);
    // A point 20 m off, level with standing eyes, straight along where the visitor points the view.
    const point = new Vector3(), warm = Math.round(move.warm / dt), n = Math.round(9 / dt);
    for (let i = -warm; i < n; i++) {
      const t = i * dt;
      landed = 0;
      w.yaw = yaw + (i >= 0 ? move.turn?.(t) ?? 0 : 0);
      w.update(dt, move.intent(Math.max(0, t)));
      if (i < 0) continue;
      camera.updateMatrixWorld(true);
      point.set(w.position.x - Math.sin(w.yaw) * Math.cos(w.pitch) * 20, w.position.y + 1.62 + Math.sin(w.pitch) * 20, w.position.z - Math.cos(w.yaw) * Math.cos(w.pitch) * 20);
      point.applyMatrix4(camera.matrixWorldInverse);
      const deg = 180 / Math.PI;
      rows.push({ t, speed: Math.hypot(w.velocity.x, w.velocity.z), up: camera.position.y - w.position.y, right: w.body.head.right, ahead: w.body.head.ahead,
        gazeX: Math.atan2(point.x, -point.z) * deg, gazeY: Math.atan2(point.y, -point.z) * deg, roll: camera.rotation.z * deg, nod: w.body.nod * deg, landed, phase: w.body.phase, breath: w.body.lungs(), effort: w.body.effort });
    }
    all[name] = rows;
  }
  writeFileSync(out, JSON.stringify(all));
} finally { await vite.close(); }
process.exit(0);
