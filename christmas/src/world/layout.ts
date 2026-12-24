import type { Vector3 } from 'three/webgpu';

/** The world is one tile, repeated without end: metres along x and along z. tools/plan.py lays it out. */
export const W = 256, D = 224;
/** Things are drawn at their nearest copy, and gone before another could be as near. */
export const REACH = 104;

/** The shortest way from a to b on ground that repeats. */
export const way = (a: number, b: number, n: number) => { const d = b - a; return d - n * Math.round(d / n); };
export const mod = (a: number, n: number) => ((a % n) + n) % n;

/** Brings a far-off position back to an identical nearer one. Returns how far it was moved. */
export function wrap(p: Vector3): [number, number] {
  const x = Math.abs(p.x) > W / 2 ? -Math.sign(p.x) * W : 0, z = Math.abs(p.z) > D / 2 ? -Math.sign(p.z) * D : 0;
  p.x += x; p.z += z;
  return [x, z];
}

/** WGSL: the copy of a place nearest the eye. */
export const NEAREST = `
fn nearest(p: vec3f, eye: vec3f) -> vec3f {
  return vec3f(p.x + ${W}.0 * round((eye.x - p.x) / ${W}.0), p.y, p.z + ${D}.0 * round((eye.z - p.z) / ${D}.0));
}`;
