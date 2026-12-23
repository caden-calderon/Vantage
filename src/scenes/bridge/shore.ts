import { shader } from '../../core/shader';
import { LAKE_Y, WRAP } from './layout';

/** Metres from the middle of the bridge to the far shore on either side, and how tall the strip is that its lights stand in. */
export const SHORE_X = 88, SHORE_TALL = 9;

/**
 * Lights across the lake: lit rooms under long eaves, a lamp here and there, mostly dark between. y is metres above the ice.
 * `soft` blurs it, for the ice. Repeats every WRAP along z.
 */
export const shoreLight = shader<'vec3'>(`
fn shoreLight(y: f32, z: f32, side: f32, soft: vec2f) -> vec3f {
  const CELL = ${(WRAP / 30).toFixed(1)};
  var sum = vec3f(0.0);
  let c = z / CELL + side * 0.31; let k0 = floor(c);
  for (var j = -1; j <= 1; j++) {
    let k = k0 + f32(j); let id = k - 30.0 * floor(k / 30.0) + select(0.0, 41.0, side > 0.0);
    let h = fract(sin(vec4f(id * 12.9898, id * 78.233, id * 39.425, id * 93.989) + 1.7) * 43758.5453);
    // A hall: a row of lit bays between posts, under one roof.
    let at = (c - k - 0.3 - 0.4 * h.x) * CELL;
    if (h.y < 0.62) {
      let half = 2.0 + 5.0 * h.z; let base = 0.9 + 1.2 * h.w; let tall = 0.75 + 0.5 * h.x;
      let bays = 1.25; let u = abs(fract(at / bays) - 0.5) * bays;
      let which = fract(sin((floor(at / bays) + id * 7.0) * 91.17) * 4375.85);
      let wide = 1.0 - smoothstep(half - soft.x, half + soft.x, abs(at));
      let post = 1.0 - smoothstep(0.42 - 0.12 - soft.x, 0.42 + soft.x, u);
      let row = smoothstep(base - 0.1 - soft.y, base + 0.1 + soft.y, y) * (1.0 - smoothstep(base + tall - 0.1 - soft.y, base + tall + 0.1 + soft.y, y)) * min(1.0, tall / (tall * 0.6 + soft.y));
      let warm = mix(vec3f(1.0, 0.5, 0.13), vec3f(1.0, 0.72, 0.36), h.w);
      sum += warm * wide * mix(post, 0.6, min(1.0, soft.x * 1.4)) * row * mix(0.15, 1.0, which * which) * (0.12 + 0.88 * h.z * h.z);
      // What the snow between spreads about it.
      let halo = vec2f(max(0.0, abs(at) - half * 0.6) / 4.2, (y - base - 0.4) / 2.6);
      sum += warm * 0.07 * (0.12 + 0.88 * h.z * h.z) * pow(max(0.0, 1.0 - dot(halo, halo) * 0.33), 3.0);
    }
    // A lamp on a post by the water.
    if (h.w > 0.5) {
      let o = vec2f((c - k - 0.15 - 0.7 * h.z) * CELL, y - 2.6 - h.x) / (vec2f(0.16, 0.16) + soft);
      sum += mix(vec3f(1.0, 0.62, 0.24), vec3f(0.8, 0.95, 1.0), step(0.86, h.y)) * pow(max(0.0, 1.0 - dot(o, o) * 0.2), 5.0) * 3.0 / (1.0 + 5.0 * soft.x + 3.0 * soft.y);
    }
  }
  // Nothing finer than the drawing can hold: such crumbs come out black.
  // Bare trees along the water stand in front of some of it.
  let t = z / 3.75 + side * 0.4; let k1 = floor(t);
  for (var j = -1; j <= 1; j++) {
    let id = k1 + f32(j); let same = id - 160.0 * floor(id / 160.0) + select(0.0, 170.0, side > 0.0);
    let h = fract(sin(vec3f(same * 17.31, same * 51.77, same * 83.11)) * 43758.5453);
    let across = (t - id - h.x) * 3.75;
    let crown = vec2f(across, y - 3.2 - 1.6 * h.y) / (vec2f(1.0 + 1.1 * h.z, 1.5) + soft);
    let trunk = exp(-pow(across / (0.13 + soft.x), 2.0)) * step(y, 4.0) * 0.13 / (0.13 + soft.x * 0.5);
    sum *= 1.0 - 0.75 * max(trunk, exp(-dot(crown, crown) * 1.2)) * step(0.35, h.z);
  }
  return max(sum - 0.002, vec3f(0.0));
}`);

/** The same lights in the ice, seen from eye: drawn out toward it and broken up, where the ice is bare. */
export const shoreMirror = shader<'vec3'>(`
fn shoreMirror(p: vec3f, eye: vec3f, rough: vec2f) -> vec3f {
  let v = normalize(p - eye); let side = sign(p.x);
  if (v.x * side < 0.05) { return vec3f(0.0); }
  let far = (${SHORE_X.toFixed(1)} * side - p.x) / v.x;
  let hit = vec2f(-v.y, v.z) * far;
  // Glancing light finds a mirror in anything smooth.
  // Ripples finer than a pixel only blur.
  let near = exp(-distance(p, eye) * 0.022);
  let gloss = 0.03 + 0.97 * pow(1.0 - clamp(-v.y, 0.0, 1.0), 5.0);
  return shoreLight(hit.x + rough.x * far * 0.03 * near, p.z + hit.y + rough.y * far * 0.012 * near, side, vec2f(0.4 + far * 0.006, 0.5 + far * 0.024)) * gloss * exp(-0.02 * far);
}`, [shoreLight]);

export const SHORE_Y = LAKE_Y;
