import { DataTexture, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three/webgpu';
import { shader } from '../../core/shader';
import { DECK_MAP } from './deckmap';
import { FIRE_HUE, fireLight } from './fires';
import { alive, ink, tint } from './moods';
import { BAY, EDGE_X, EDGE_Y, HALF_WIDTH, LAKE_Y, LAMP_X, LAMP_Y, LIP_X, RAIL_TOP, RISE, SWELL, WRAP } from './layout';

// The lamps are straight strips along the bridge, so the light in the air needs no volume texture:
// in a frame that follows the deck, the field is the same at every z, and a strip's light at a
// distance r has a closed form (it arrives evenly spread over angle, with strength 1/r).
// The dark shaft is not drawn anywhere: it is the air the handrails keep these strips from lighting.
const el = Math.hypot(EDGE_X - LAMP_X, EDGE_Y - LAMP_Y);
const f = (n: number) => n.toFixed(6);
/** A wave that comes out whole over WRAP. */
const wave = (n: number) => f((2 * Math.PI * n) / WRAP);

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

/** Where the ice that shines begins and about where its light gives out, from the middle of the bridge; how it fades between. ICE and SHORE in tools/lights.py. */
export const ICE_FROM = 5.4, ICE_FADE = 9, ICE_TO = ICE_FROM + 1.1 * ICE_FADE;

/**
 * The air over ice that shines: seen from anywhere it is a wide strip too, and gives light by the angle it fills, less of it the higher it has had to come.
 * The ledge and the handrails cut into that angle, so over the deck stands a tent of dark air, and past the railings the light climbs.
 */
const iceAir = shader<'float'>(`
fn iceAir(p: vec3f, v: vec3f, k: f32) -> f32 {
  let y = p.y - deckH(p.z); let h = max(p.y - ${f(LAKE_Y)}, 0.05);
  var sum = 0.0;
  for (var i = 0; i < 2; i++) {
    let s = f32(i) * 2.0 - 1.0; let x = p.x * s;
    // The nearest ice in sight, past the ledge and past the handrail.
    var near = ${f(ICE_FROM)};
    if (x < ${f(LIP_X)} && y > -0.3) { near = max(near, x + (${f(LIP_X)} - x) * h / max(y, 0.02)); }
    if (x < ${f(EDGE_X)}) { near = max(near, x + (${f(EDGE_X)} - x) * h / max(y - ${f(EDGE_Y)}, 0.02)); }
    if (near >= ${f(ICE_TO)}) { continue; }
    let a = atan2(near - x, h); let b = atan2(${f(ICE_TO)} - x, h);
    let mid = a + 0.35 * (b - a);
    let toward = 1.0 - k * (sin(mid) * s * v.x - cos(mid) * v.y);
    sum += (b - a) * (1.0 - k * k) / (toward * toward) * smoothstep(${f(ICE_TO)}, ${f(ICE_FROM + 0.35 * (ICE_TO - ICE_FROM))}, near);
  }
  return sum * exp(-0.07 * h);
}`, [deckH]);

/** A low sky as the haze shows it, toward +x (s = 1) or -x: far off, so it is the same from everywhere, and the falling snow spreads it wide. */
export const lowSky = shader<'float'>(`
fn lowSky(v: vec3f, s: f32) -> f32 {
  let round_ = 0.5 + 0.5 * v.x * s / max(length(v.xz), 0.05);
  // Against the ground there is no sky behind the snow to shine through it.
  let up = max(v.y, -1.3 * v.y);
  return round_ * round_ * (0.62 * exp(-up * 5.5) * round_ * round_ + 0.38 * exp(-up * 1.7)) + 0.06;
}`);

/** All the light in the air of a place, whatever its mood is lit by. glow: shares of the strips, a low sky to one side or the other, the ice, and what comes evenly from all round. */
export const glowAt = shader<'float'>(`
fn glowAt(p: vec3f, v: vec3f, air: vec3f, glow: vec4f) -> f32 {
  var sum = glow.w;
  if (glow.x > 0.0) { sum += glow.x * airLight(p, v, air); }
  // What is left of failing strips lights the snow just over it.
  if (glow.x < 0.0) { let on = alive(p.z, sign(p.x)); if (on > 0.0) { sum -= glow.x * on * airLight(p, v, air); } }
  if (glow.y != 0.0) { sum += abs(glow.y) * lowSky(v, sign(glow.y)); }
  if (glow.z > 0.0) { sum += glow.z * iceAir(p, v, air.y); }
  return sum;
}`, [airLight, alive, lowSky, iceAir]);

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

/** The pictures tools/deck/light.py makes: what one side of the bridge throws on the snow, by the lamps or (`more`) by the other hills' lights. They wrap along the bay. */
export function deckMap(more = false): DataTexture {
  const { w, h } = DECK_MAP, data = more ? DECK_MAP.more : DECK_MAP.data, t = new DataTexture(Uint8Array.from(atob(data), (c) => c.charCodeAt(0)), w, h);
  t.wrapT = RepeatWrapping;
  t.magFilter = LinearFilter; t.minFilter = LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 8;
  t.needsUpdate = true;
  return t;
}

/** How far a ledge as steep as `rise` (height over distance) leaves one side's light: what comes in level, and what comes down. */
const past = shader<'vec2'>(`
fn past(rise: f32) -> vec2f {
  let c = 1.0 / sqrt(1.0 + rise * rise);
  return vec2f(1.0 - rise * c, c);
}`);

/**
 * Light on the deck's snow: x from the lamps, by way of the stone they burn on, and y from the glowing air, against `ambient`.
 * Each side of the bridge is a light of its own, as a vector, so snow that leans toward it brightens and snow that leans away goes dark.
 * rise: the steepest thing standing between this spot and +x, and -x (height over distance). dx, dy: how q changes from pixel to pixel.
 */
export const deckLight = shader<'vec2'>(`
fn deckLight(q: vec2f, n: vec3f, rise: vec2f, dx: vec2f, dy: vec2f, map: texture_2d<f32>, smp: sampler) -> vec2f {
  var sum = vec2f(0.0);
  for (var i = 0; i < 2; i++) {
    let s = 1.0 - 2.0 * f32(i);
    let u = sqrt(clamp(${f(DECK_MAP.foot)} - q.x * s, 0.0, ${f(DECK_MAP.across)}) * ${f(1 / DECK_MAP.across)});
    let k = -s * ${f(0.5 / DECK_MAP.across)} / max(u, 0.06);
    let m = textureSampleGrad(map, smp, vec2f(u, q.y * ${f(1 / BAY)} - 0.5), vec2f(dx.x * k, dx.y * ${f(1 / BAY)}), vec2f(dy.x * k, dy.y * ${f(1 / BAY)}));
    // The snow's own slope is a ledge too.
    let ledge = max(select(rise.y, rise.x, i == 0), -n.x * s / max(n.y, 0.05));
    let air = m.r * m.r * ${f(DECK_MAP.air / 0.026)}; let lamp = m.b * m.b * ${f(DECK_MAP.lamp * 0.65)};
    let level = vec2f(m.a, m.g) / max(vec2f(1.0) - vec2f(m.a, m.g), vec2f(0.05));
    let open = past(max(ledge, 0.0));
    sum.y += air * max(0.0, level.y * open.x * n.x * s + open.y * n.y);
    // Lit stone is a narrow light, low over the snow: a ledge throws a soft shadow.
    let height = 1.0 / max(level.x, 0.2);
    sum.x += lamp * max(0.0, level.x * n.x * s + n.y) * (1.0 - smoothstep(0.35 * height, 1.5 * height, ledge));
  }
  return sum;
}`, [past]);

/**
 * The deck's snow by whatever else lights a mood: the low skies past the railing on their own side and back off the stone across, the high one, the ice by way of
 * the stone and the air it lights, and fires. As `deckLight`, but in colour. ends: the steepest thing along the bridge; open: how much of the sky is in sight past the snow round here.
 */
export const otherLight = shader<'vec3'>(`
fn otherLight(q: vec2f, n: vec3f, rise: vec2f, ends: f32, open: f32, dx: vec2f, dy: vec2f, mood: f32, awake: f32, burning: f32, map: texture_2d<f32>, smp: sampler, fires: texture_2d<f32>, inks: texture_2d<f32>, inkS: sampler) -> vec3f {
  let east = tint(mood, ${ink('east')}, inks, inkS); let west = tint(mood, ${ink('west')}, inks, inkS);
  let high = tint(mood, ${ink('high')}, inks, inkS); let below = tint(mood, ${ink('below')}, inks, inkS);
  var sum = vec3f(0.0); var sky = 0.0;
  for (var i = 0; i < 2; i++) {
    let s = 1.0 - 2.0 * f32(i); let wall = max(${f(DECK_MAP.foot)} - q.x * s, 0.0);
    let u = sqrt(clamp(wall, 0.0, ${f(DECK_MAP.across)}) * ${f(1 / DECK_MAP.across)});
    let k = -s * ${f(0.5 / DECK_MAP.across)} / max(u, 0.06);
    let m = textureSampleGrad(map, smp, vec2f(u, q.y * ${f(1 / BAY)} - 0.5), vec2f(dx.x * k, dx.y * ${f(1 / BAY)}), vec2f(dy.x * k, dy.y * ${f(1 / BAY)}));
    let ledge = max(max(select(rise.y, rise.x, i == 0), -n.x * s / max(n.y, 0.05)), 0.0);
    let level = m.g / max(1.0 - m.g, 0.05); let clear = past(ledge); let across = n.x * s;
    sum += select(west, east, i == 0) * m.r * m.r * ${f(DECK_MAP.out)} * max(0.0, level * clear.x * across + clear.y * n.y);
    sum += select(east, west, i == 0) * m.a * m.a * ${f(DECK_MAP.back)} * max(0.0, 0.6 * across + n.y);
    sum += below * m.b * m.b * ${f(DECK_MAP.below)} * max(0.0, 0.8 * clear.x * across + clear.y * n.y);
    sky += 0.5 * wall / sqrt(wall * wall + 1.0);
  }
  sum += high * sky * open * (0.35 + 0.65 * n.y);
  sum *= awake;
  if (burning > 0.0) { sum += ${FIRE_HUE} * fireLight(q, n, rise, ends, fires); }
  return sum;
}`, [past, fireLight, tint]);

/** 1 where snow lies on the deck, 0 where the strip along the railing's foot is swept and wet. rough: unevenness of the edge in metres. */
export const settled = shader<'float'>(`
fn settled(q: vec2f, rough: f32) -> f32 {
  let z = q.y + sign(q.x) * 37.0;
  let wide = 0.16 + 0.03 * sin(z * ${wave(173)}) + 0.03 * sin(z * ${wave(419)} + 1.3) + 0.015 * sin(z * ${wave(1187)} + 0.4);
  return smoothstep(0.0, 0.2, ${f(DECK_MAP.foot)} - abs(q.x) - wide - rough);
}`);
