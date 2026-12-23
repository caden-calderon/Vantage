import { shader } from '../../core/shader';
import { EDGE_X, EDGE_Y, HALF_WIDTH, LAMP_X, LAMP_Y, RAIL_TOP, RISE, SWELL } from './layout';

// The lamps are straight strips along the bridge, so the light in the air needs no volume texture:
// in a frame that follows the deck, the field is the same at every z, and a strip's light at a
// distance r has a closed form (it arrives evenly spread over angle, with strength 1/r).
// The dark shaft is not drawn anywhere: it is the air the handrails keep these strips from lighting.
const el = Math.hypot(EDGE_X - LAMP_X, EDGE_Y - LAMP_Y);
const f = (n: number) => n.toFixed(6);

export const deckH = shader(`
fn deckH(z: f32) -> f32 {
  return ${f(RISE)} * (0.5 + 0.5 * cos(z * ${f((2 * Math.PI) / SWELL)}));
}`);

/** 1 where the strip is in view past the handrail's edge. n points from the strip, x outward. */
const pastRail = shader(`
fn pastRail(n: vec2f, soft: f32) -> f32 {
  let c = ${f((EDGE_X - LAMP_X) / el)} * n.y - ${f((EDGE_Y - LAMP_Y) / el)} * n.x;
  return smoothstep(-soft, soft, -c);
}`);

const strength = shader(`
fn strength(n: vec2f) -> f32 {
  // Aimed up and a little outward.
  let c = max(0.0, n.x * 0.21 + n.y * 0.978);
  return c * c * 0.95 + 0.05;
}`);

/** Light scattered toward the eye per unit of density. v: unit vector from the eye. air: extinction, forwardness, multiple scattering. */
export const airLight = shader(`
fn airLight(p: vec3f, v: vec3f, air: vec3f) -> f32 {
  let y = p.y - deckH(p.z);
  let k = air.y;
  // The strip is taken from four ways along it, in two pairs that differ only in sign: 1/(a+b)^2 + 1/(a-b)^2 = 2(a^2+b^2)/(a^2-b^2)^2.
  let e = k * v.z * vec2f(0.383, 0.924); let e2 = e * e;
  var direct = 0.0;
  var many = 0.0;
  for (var i = 0; i < 2; i++) {
    let s = f32(i) * 2.0 - 1.0;
    let d = vec2f(p.x * s - ${f(LAMP_X)}, y - ${f(LAMP_Y)});
    let r = max(length(d), 0.18);
    let n = d / r;
    let a = 1.0 + k * (n.x * s * v.x + n.y * v.y) * vec2f(0.924, 0.383); let a2 = a * a;
    let gap = a2 - e2;
    let phase = dot((a2 + e2) / (gap * gap), vec2f(0.5 * (1.0 - k * k)));
    direct += pastRail(n, 0.035) * strength(n) * phase / (r * (1.0 + air.x * 0.65 * r));
    many += 1.0 / ((r + 5.0) * (1.0 + 0.028 * r));
  }
  return direct + air.z * many;
}`, [deckH, pastRail, strength]);

/** Light landing on a surface: x straight from the strips, y from the glowing air. wrap: how far light bleeds round (snow). */
export const surfaceLight = shader(`
fn surfaceLight(p: vec3f, n: vec3f, wrap: f32) -> vec2f {
  let y = p.y - deckH(p.z);
  var direct = 0.0;
  for (var i = 0; i < 2; i++) {
    let s = f32(i) * 2.0 - 1.0;
    let d = vec2f(p.x * s - ${f(LAMP_X)}, y - ${f(LAMP_Y)});
    let r = max(length(d), 0.12);
    let u = d / r;
    let facing = max(0.0, (-dot(vec2f(n.x * s, n.y), u) + wrap) / (1.0 + wrap));
    // The railing's own parts below the handrail are shaped by which way they face, not by its shadow.
    // Posts and lions stand between the handrails, so above it only part of the strip is cut off.
    let above = smoothstep(${f(RAIL_TOP - 0.04)}, ${f(RAIL_TOP + 0.02)}, y);
    let own = smoothstep(${f(HALF_WIDTH + 0.015)}, ${f(HALF_WIDTH + 0.09)}, p.x * s) * step(p.x * s, 4.5) * (1.0 - 0.3 * above);
    direct += 2.0 * facing * max(own, pastRail(u, 0.05)) * strength(u) / r;
    // Between panel and handrail the light bounces off lit stone on every side.
    direct += 1.1 * own * (1.0 - above) * smoothstep(0.5, 0.6, y) * (1.0 - smoothstep(0.8, 0.86, y)) * smoothstep(${f(HALF_WIDTH)}, ${f(HALF_WIDTH + 0.22)}, p.x * s);
  }
  // Overhead is the dark shaft, so the deck is lit mostly from the bright air to either side.
  let sideways = max(0.0, dot(n, vec3f(0.89, 0.45, 0.0))) + max(0.0, dot(n, vec3f(-0.89, 0.45, 0.0)));
  let ends = 0.35 * abs(n.z);
  let wall = ${f(HALF_WIDTH)} - abs(p.x);
  let shade = 1.0 - 0.72 * exp(-max(wall, 0.0) / 0.3) * exp(-max(y, 0.0) / 0.35) * step(0.0, wall);
  return vec2f(direct, (0.12 + 0.2 * max(0.0, n.y) + 0.62 * sideways + ends) * shade);
}`, [deckH, pastRail, strength]);

/**
 * Light on the deck's snow from the glowing air. It arrives from both sides about 40 degrees up, and along the bridge,
 * never from overhead (measured by integrating airLight over the sky at the deck). open: how much of the glow toward
 * +x, -x and along z gets past the snow around this point.
 */
export const deckLight = shader(`
fn deckLight(x: f32, n: vec3f, open: vec3f) -> f32 {
  let wrap = 0.2;
  let side = x / ${f(HALF_WIDTH)};
  let r = max(0.0, (dot(n, vec3f(0.77, 0.64, 0.0)) + wrap) / (1.0 + wrap)) * (1.0 + 0.21 * side);
  let l = max(0.0, (dot(n, vec3f(-0.77, 0.64, 0.0)) + wrap) / (1.0 + wrap)) * (1.0 - 0.21 * side);
  let ends = max(0.0, dot(n, vec3f(0.0, 0.5, 0.86)) + wrap) + max(0.0, dot(n, vec3f(0.0, 0.5, -0.86)) + wrap);
  // A little more of the sky is lit near the sides; right at the railing's foot the stone takes it away again.
  let wall = (1.0 + 0.14 * side * side) * (1.0 - 0.35 * exp(-max(${f(HALF_WIDTH - 0.06)} - abs(x), 0.0) / 0.05));
  return (0.04 + 0.5 * (r * open.x + l * open.y) + 0.12 * ends * open.z) * wall;
}`);
