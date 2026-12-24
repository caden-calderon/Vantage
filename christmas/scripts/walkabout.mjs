// Lets a thousand visitors wander at random for half a minute each and counts who ends up inside something, falls through the snow or never gets anywhere.
// usage: node scripts/walkabout.mjs [VISITORS] [SECONDS]      runs the page's own code through scripts/shoot.mjs
import { spawnSync } from 'node:child_process';
const [, , many = '400', secs = '25'] = process.argv;
const code = `
  let seed = 7; const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647), W = 256, D = 224, g = scene.ground, b = scene.blocks, V = scene.camera.position.constructor;
  const bins = b.bins, all = [...new Set(bins.flat())], way = (a, c, n) => { const d = c - a; return d - n * Math.round(d / n); };
  const inside = (p) => all.find((o) => { const x = way(o.x, p.x, W), z = way(o.z, p.z, D); if (Math.hypot(x, z) > o.r + 0.2) return false; if (!o.poly) return Math.hypot(x, z) < o.r + 0.2; const q = o.poly, n = q.length; for (let i = 0; i < n; i += 2) { const ax = q[i], az = q[i + 1], ex = q[(i + 2) % n] - ax, ez = q[(i + 3) % n] - az; if ((x - ax) * ez - (z - az) * ex > 0) return false; } return true; });
  let stuck = 0, within = 0, wild = 0, most = 0; const where = [];
  for (let k = 0; k < ${many}; k++) {
    const p = new V((rand() - 0.5) * W, 0, (rand() - 0.5) * D); g.confine(p); let a = rand() * 6.3, went = 0, y = g.height(p.x, p.z);
    for (let t = 0; t < ${secs}; t += 1 / 30) {
      const x = p.x, z = p.z; a += (rand() - 0.5) * 0.25; p.x -= Math.sin(a) * 0.09; p.z -= Math.cos(a) * 0.09; g.confine(p); const step = Math.hypot(p.x - x, p.z - z); went += step; most = Math.max(most, step); if (step < 0.02) a += 0.4;
      g.wrap(p); const h = g.height(p.x, p.z); if (Math.abs(h - y) > 0.3) { wild++; if (where.length < 6) where.push('jump ' + [p.x, p.z, h - y].map((v) => v.toFixed(1))); } y = h;
    }
    const o = inside(p); if (o) { within++; if (where.length < 6) where.push('inside ' + [p.x, p.z].map((v) => v.toFixed(1))); }
    if (went < ${secs} * 0.7) { stuck++; if (where.length < 6) where.push('stuck ' + [p.x, p.z].map((v) => v.toFixed(1))); }
  }
  console.error('of ${many}: inside something ' + within + ', stuck ' + stuck + ', sudden steps in height ' + wild + ', longest move in a frame ' + most.toFixed(2) + ' m; solids ' + all.length + ' ' + where.join(' | '));`;
const r = spawnSync('node', ['scripts/shoot.mjs', 'out/walkabout', '320x180'], { env: { ...process.env, EVAL: code }, encoding: 'utf8' });
console.log((r.stdout + r.stderr).split('\n').filter((l) => /^! |Not ready/.test(l)).join('\n') || r.stdout + r.stderr);
