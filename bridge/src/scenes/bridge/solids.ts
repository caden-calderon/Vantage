import { BufferAttribute, BufferGeometry, CustomBlending, type Data3DTexture, DoubleSide, FrontSide, Group, InterpolationSamplingMode, InterpolationSamplingType, Mesh, type Node, NodeMaterial, OneFactor, type PerspectiveCamera, Scene, type Side, type Vector3, Vector4, type WebGPURenderer } from 'three/webgpu';
import { attribute, cameraPosition, normalGeometry, normalWorld, positionGeometry, positionWorld, sampler, screenCoordinate, texture, texture3D, uniform, uv, varying, vec2, vec4 } from 'three/tsl';
import { shader } from '../../core/shader';
import { Deck, glint } from './deck';
import type { PrintMaps } from './footprints';
import { FIRE_HUE, FIRE_X, FIRE_Y, type Fires, fireAt, fireLight } from './fires';
import { BAY, LAKE_Y, LAMP_X, LAMP_Y, SWELL, WRAP, deckHeight } from './layout';
import { ICE_FADE, ICE_FROM, deckH, deckLight, deckMap, lowSky, otherLight, settled, surfaceLight } from './light';
import { Balustrade, type Carvings } from './carvings';
import { CLOSE, COARSE, TEXELS } from './grit';
import { INKS, burnt, ink, ink4, moodAt, tint } from './moods';
import { Shade, stormShade } from './shade';
import { SHORE_TALL, SHORE_X, shoreLight, shoreMirror } from './shore';
import { awake } from './strange';
import { stormLight } from './storm';
import type { View } from './view';

/** Brightness of the lights across the lake, before the air between takes most of it. */
const SHINE = 4.4;

/** Value noise in 0..1. */
export const grain = shader(`
fn grain(p: vec3f) -> f32 {
  let i = floor(p); let u = fract(p); let w = u * u * (3.0 - 2.0 * u);
  var s = 0.0;
  for (var k = 0; k < 8; k++) {
    let o = vec3f(f32(k & 1), f32((k >> 1) & 1), f32((k >> 2) & 1));
    let h = fract(sin(dot(i + o, vec3f(127.1, 311.7, 74.7))) * 43758.5453);
    let q = mix(1.0 - w, w, o);
    s += h * q.x * q.y * q.z;
  }
  return s;
}`);

/** How much of the glowing air a surface looks at: it lies to both sides, low, brightest over the near lamps, with the dark shaft overhead. */
const skyward = shader(`
fn skyward(n: vec3f, side: f32) -> f32 {
  let sides = max(vec2f(dot(n, vec3f(0.84 * side, 0.54, 0.0)), dot(n, vec3f(-0.84 * side, 0.54, 0.0))) + 0.08, vec2f(0.0));
  return 0.05 + dot(sides, vec2f(0.75, 0.4)) + 0.1 * abs(n.z);
}`);

/** The most each light in tools/lights.py can hold, in the order it keeps them. */
const MOST = { sky: 'vec4f(1.25, 1.25, 1.1, 1.5)', low: 'vec2f(1.5, 0.4)' };

/** Stone, deck, ice: everything the snow falls on. */
export class Solids {
  readonly scene = new Scene();
  private swell: Mesh[] = [];
  readonly shade: Shade;
  /** Height of the mirror in which the other bridge hangs, overhead. 0: there is none. */
  mirror = 0;
  private drawn = false;
  private above = new Group();
  private over = new Group();
  private deck: Deck;
  private balustrade: Balustrade;
  private owned: { dispose(): void }[] = [];

  constructor(private view: View, prints: PrintMaps, carvings: Carvings, cloud: Data3DTexture, wake: Node<'vec3'>, above: Node<'float'>, fires: Fires) {
    const v = view, noise = texture3D(cloud);
    this.shade = new Shade(carvings);
    this.owned.push(this.shade);
    const { moods, power, ambient } = v;
    // The lamps' colour, and the glowing air's, where a point stands.
    const mood = moodAt({ z: positionWorld.z, ...moods.place }), here = (row: number) => tint({ mood, row, ...moods.paints }).mul(awake({ z: positionWorld.z, wake }));
    // Worked out on corners, of which there are very many: two looks at the moods' picture say it all. Failing strips burn only in places.
    const wakes = awake({ z: positionWorld.z, wake }), first = ink4({ mood, row: 0, ...moods.paints }).toVar(), second = ink4({ mood, row: INKS.indexOf('spill'), ...moods.paints }).toVar();
    const lamp = varying(burnt({ lamp: first.rgb, failing: second.a, z: positionWorld.z, side: positionWorld.x.sign() }).mul(wakes)), air = varying(second.rgb.mul(wakes));
    // Which mood it is, whether anything but the lamps lights it, and how much of its light is awake; and whether the strips' light changes on its way.
    const other = varying(vec4(mood, first.a, wakes, second.a)), burning = fires.burning;
    const stone = this.solid(shader<'vec3'>(`
fn stone(p: vec3f, n0: vec3f, kind: f32, lamp: vec3f, air: vec3f, power: f32, ambient: f32, outside: vec3f, below: vec3f) -> vec3f {
  if (kind > 1.5) { return lamp * power * 26.0; }
  let snow = clamp(kind, 0.0, 1.0);
  let near = grain(p * 90.0) - 0.5;
  let worn = grain(p * 7.0) * 0.6 + grain(p * 23.0) * 0.4;
  let n = normalize(n0 + (vec3f(grain(p * 60.0), grain(p * 60.0 + 17.0), grain(p * 60.0 + 41.0)) - 0.5) * mix(0.1, 0.16, snow));
  let e = surfaceLight(p, n, snow * 0.55);
  // Weathered marble: greyer in the hollows, streaked by run-off.
  let marble = vec3f(0.6, 0.57, 0.52) * (0.62 + 0.55 * worn + 0.12 * near);
  let albedo = mix(marble, vec3f(0.9, 0.89, 0.87) * (0.96 + 0.08 * near), snow);
  return albedo * (lamp * e.x * power * 1.0 + air * e.y * ambient * 0.8 + outside * max(0.0, n.x * sign(p.x)) * 0.8 + below * (0.42 - 0.42 * n.y));
}`, [grain, surfaceLight])({ outside: varying(positionWorld.x.greaterThan(0).select(here(INKS.indexOf('east')), here(INKS.indexOf('west')))), below: varying(here(INKS.indexOf('below'))), p: positionWorld, n0: normalWorld, kind: varying(attribute('kind', 'float')), lamp, air, power, ambient }));
    // Carvings arrive with their light baked in: red from the lamps, green from the bright air, blue is snow. See tools/lions/bake.py.
    // `from`: whether the other lights come from the corners, from a picture, or from the picture and then the corners as it gets too fine to read.
    const carved = (melting: boolean, detail: boolean, from: 'corners' | 'picture' | 'both') => shader<'vec3'>(`
fn carved(p: vec3f, n0: vec3f, baked: vec3f, lamp: vec3f, air: vec3f, power: f32, ambient: f32, pixel: vec2f, eye: vec3f, place: vec2f, band: vec4f, noise: texture_3d<f32>, noiseS: sampler, grit: texture_2d<f32>, powder: texture_2d<f32>, gritS: sampler, sides: texture_2d<f32>, sidesS: sampler,
  other: vec4f, lion: f32, broad: f32, skies0: vec4f, lows0: vec2f, ${from === 'corners' ? '' : 'at: vec2f, more: texture_2d<f32>, moreS: sampler, '}others: texture_2d<f32>, fires: texture_2d<f32>, burning: f32, above: f32, inks: texture_2d<f32>, inkS: sampler) -> vec3f {
${from === 'corners' ? '' : `  let ax = dpdx(at) * vec2f(0.5, 1.0); let ay = dpdy(at) * vec2f(0.5, 1.0);`}
  let dx = dpdx(p.xz); let dy = dpdy(p.xz);
${detail ? `
  let wide = vec2f(length(dpdx(p)), length(dpdy(p)));` : ''}
${melting ? `
  // Where two levels of detail meet, each draws the pixels the other leaves out, more and more of them over a few metres.
  let away = abs(p.z - eye.z);
  let pick = fract(52.9829189 * fract(dot(floor(pixel), vec2f(0.06711056, 0.00583715))));
  // A hair of overlap: a pixel both leave out is a hole with a lamp behind it.
  if (pick >= smoothstep(band.x, band.y, away + 0.08) || pick < smoothstep(band.z, band.w, away)) { discard; }` : ''}
  // Kept in range: a value run wild on one pixel at an edge blooms into a flash across the frame.
  let held = clamp(baked, vec3f(0.0), vec3f(1.0));
  let light = held.rg * held.rg * vec2f(4.0, 1.6);
  let n = normalize(n0);
  let q = vec3f(p.x, p.y - deckH(p.z), p.z);
  let side = sign(p.x);
${detail ? `
  // Grain finer than the baked light, laid on whichever way the surface mostly faces: a close tile, and the same turned and larger. Finer than a pixel it evens out to nothing.
  let px = max(min(wide.x, wide.y), 0.4 * max(wide.x, wide.y));
  let lod = log2(max(px, 1e-5) * ${(CLOSE * TEXELS).toFixed(1)});
  let edge = smoothstep(0.02, 0.2, held.b) * (1.0 - smoothstep(0.75, 0.98, held.b));
  let close = 1.0 - smoothstep(3.0, 4.2, lod);
  var slope = vec3f(0.0); var tall = 0.0;
  if (close > 0.0) {
    let far = abs(n); let top = far.y > max(far.x, far.z); let end = !top && far.z > far.x;
    let on = select(select(q.zy, q.xy, end), q.zx, top);
    let lod2 = max(0.0, lod - ${Math.log2(CLOSE / COARSE).toFixed(3)});
    var g: vec2f;
    if (held.b > 0.5) {
      let g1 = textureSampleLevel(powder, gritS, on * ${CLOSE.toFixed(2)}, lod).rgb - 0.5; let g2 = textureSampleLevel(powder, gritS, on.yx * ${COARSE.toFixed(1)} + 0.31, lod2).rgb - 0.5;
      g = 2.0 * g1.xy + 1.4 * g2.yx;
      tall = g1.z + g2.z;
    } else {
      // On the flat faces the larger one is drawn out slantwise: the mason's chisel.
      let flat = q.y < 1.04 && far.x > 0.93;
      let g1 = textureSampleLevel(grit, gritS, on * ${CLOSE.toFixed(2)}, lod).rgb - 0.5;
      let g2 = textureSampleLevel(grit, gritS, select(on.yx, vec2f(on.x + on.y, (on.y - on.x) * 0.3), flat) * ${COARSE.toFixed(1)} + 0.31, lod2).rgb - 0.5;
      g = 2.0 * g1.xy + 1.4 * select(g2.yx, g2.xx, flat);
      tall = g1.z + 0.45 * g2.z;
    }
    slope = select(select(vec3f(0.0, g.y, g.x), vec3f(g.x, g.y, 0.0), end), vec3f(g.y, 0.0, g.x), top);
    slope *= close; tall *= close;
  }
  // Where snow gives out it breaks along its own grain, not in a blur.
  let snow = smoothstep(0.42, 0.58, held.b + edge * tall * 1.3);
  let m = normalize(n - (slope - n * dot(n, slope)) * mix(0.75, 0.6, snow));` : `
  let tall = 0.0;
  let snow = smoothstep(0.25, 0.7, held.b);
  let m = n;`}
  var albedo = vec3f(0.9, 0.89, 0.87) * (0.96 + 0.1 * tall); var rime = 0.0; var slick = 0.25;
  if (snow < 0.99) {
    let cloudy = textureSampleLevel(noise, noiseS, q * 0.65, 0.0).r;
    let worn = textureSampleLevel(noise, noiseS, q * 3.35 + 0.37, 0.0).r;
    let streak = textureSampleLevel(noise, noiseS, q * vec3f(2.1, 0.16, 2.1) + 0.71, 0.0).r;
    let fine = textureSampleLevel(noise, noiseS, q * 13.35, 0.0).r - 0.5;
    // Old white marble: cloudy, with grey veins, rust where iron bled, dark runs below ledges and grime in the hollows.
    // No two stretches of the bridge have weathered, or caught the wind, alike.
    let vein = pow(max(0.0, 1.0 - abs(2.0 * textureSampleLevel(noise, noiseS, q * vec3f(0.7, 1.1, 0.4) + 0.09 * worn, 0.0).r - 1.0)), 12.0) * smoothstep(0.35, 0.65, cloudy);
    let run = smoothstep(0.52, 0.85, streak) * (1.0 - smoothstep(0.2, 0.75, abs(n.y)));
    let grime = smoothstep(0.32, 0.06, held.g * held.g * 1.6);
    var marble = vec3f(0.62, 0.59, 0.54) * (0.62 + 0.36 * cloudy + 0.26 * worn + 0.16 * fine);
    marble = mix(marble, marble * vec3f(0.6, 0.63, 0.68), 0.75 * vein);
    marble = mix(marble, marble * vec3f(0.6, 0.55, 0.48), clamp(0.6 * run + 0.4 * grime + 0.5 * (place.x - 0.5), 0.0, 1.0));
    marble = mix(marble, marble * vec3f(1.12, 0.86, 0.6), 0.5 * smoothstep(0.72, 0.95, cloudy));
    // Dirt sits in the pores.
    marble *= clamp(1.0 + 2.2 * min(tall, 0.0) + 0.5 * max(tall, 0.0), 0.35, 1.2);
    // Rime: it settles on whatever looks up, in patches, and thickly where the wind drove it.
    let patches = smoothstep(0.38, 0.72, 0.5 * worn + 0.5 * cloudy + 0.25 * fine + 0.4 * (place.y - 0.5));
    rime = (1.0 - snow) * clamp(smoothstep(0.1, 0.75, m.y + 0.9 * tall) * (0.35 + 0.65 * patches) + (0.15 + 0.85 * patches) * smoothstep(0.005, 0.045, tall + 0.08 * fine), 0.0, 1.0);
    albedo = mix(mix(marble, vec3f(0.86, 0.86, 0.85), 0.85 * rime), albedo, snow);
    slick = mix(mix(0.5, 1.0, smoothstep(0.35, 0.75, worn)) * (1.0 - 0.7 * rime), 0.25, snow);
  }
  // The glow's own shading is gentle: deepen it so the carving reads, and let snow pass on the light it takes in.
  let glow = light.y * pow(light.y / 0.3 + 0.02, 0.9) * mix(0.5, 1.9 + 1.3 * clamp(n.y, 0.0, 1.0), snow);
  var turned = vec2f(1.0);
  var shine = vec3f(0.0);
${detail ? `
  // Where the strips are out all of this comes to nothing.
  if (close > 0.0 && lamp.r + air.b > 0.0) {
    // Baked light has no direction left in it, but the scene has: what the grain turns toward the light gains, what it turns away loses.
    let hollow = clamp(1.0 + mix(1.6, 1.1, snow) * tall, 0.45, 1.3);
    let down = normalize(vec2f(side * ${LAMP_X.toFixed(3)} - p.x, ${LAMP_Y.toFixed(3)} - q.y));
    // Out of the strip's sight, its light comes back off snow and stone, from outside and above.
    let from_ = normalize(mix(vec3f(side * 0.6, 0.7, 0.0), vec3f(down, 0.0), smoothstep(-0.15, 0.2, dot(n.xy, down))));
    let soft = mix(0.25, 0.45, snow);
    turned = clamp(vec2f((max(dot(m, from_), 0.0) + soft) / (max(dot(n, from_), 0.0) + soft), skyward(m, side) / skyward(n, side)), vec2f(0.3), vec2f(2.2)) * hollow;
    turned = mix(vec2f(1.0), turned, close);
    // A little gloss: the bright air to either side mirrored in worn stone and thin ice, and the strip itself where it is in sight.
    let v = normalize(p - eye);
    let back = reflect(v, m);
    let graze = 0.035 + 0.5 * pow(1.0 - clamp(-dot(v, m), 0.0, 1.0), 5.0);
    let bright = smoothstep(0.05, 0.85, abs(back.x)) * smoothstep(-0.3, 0.2, back.y) * (1.0 - 0.8 * smoothstep(0.6, 1.0, back.y)) + 0.15;
    let hot = pow(max(dot(normalize(back.xy + 1e-4), down), 0.0), 24.0) * light.x;
    var spark = 0.0;
    if (px < 0.004 && snow + rime > 0.3) { spark = glint(select(q.yz, q.xz, abs(n.y) > 0.6), v, px) * (1.0 - smoothstep(0.002, 0.004, px)) * max(snow, 0.6 * rime); }
    shine = slick * graze * (air * bright * min(light.y / 0.3, 1.3) * ambient * 9.0 + lamp * hot * power * 5.0) * hollow + spark * (3.0 * air * light.y * ambient * 2.5 + 2.0 * lamp * light.x * power);
    shine *= close;
  }` : ''}
  var burns = lamp;
  if (other.w < 0.0) { burns = mix(tint(other.x, ${ink('faint')}, inks, inkS) * other.z, lamp, smoothstep(0.008, 0.11, light.x)); }
  var stone = albedo * (burns * light.x * turned.x * power * 3.2 + air * glow * turned.y * ambient * 2.5) + shine;
  if (other.y > 0.0) {
    // What else there is to see by on this hill, each light from its own place.
${from === 'corners' ? `    let skies = clamp(skies0, vec4f(0.0), vec4f(1.0)); let lows = clamp(lows0, vec2f(0.0), vec2f(1.0));` : `
${from === 'picture' ? `
    let left = textureSampleGrad(more, moreS, at * vec2f(0.5, 1.0), ax, ay).rgb; let right = textureSampleGrad(more, moreS, at * vec2f(0.5, 1.0) + vec2f(0.5, 0.0), ax, ay).rgb;
    let skies = vec4f(left, right.x); let lows = right.yz;` : `
    let a = length(ax * vec2f(2.0, 1.0)) * 896.0; let b = length(ay * vec2f(2.0, 1.0)) * 896.0; let coarse = smoothstep(1.5, 4.0, max(min(a, b), max(a, b) / 8.0));
    var skies = clamp(skies0, vec4f(0.0), vec4f(1.0)); var lows = clamp(lows0, vec2f(0.0), vec2f(1.0));
    if (coarse < 1.0) {
      let left = textureSampleGrad(more, moreS, at * vec2f(0.5, 1.0), ax, ay).rgb; let right = textureSampleGrad(more, moreS, at * vec2f(0.5, 1.0) + vec2f(0.5, 0.0), ax, ay).rgb;
      skies = mix(vec4f(left, right.x), skies, coarse); lows = mix(right.yz, lows, coarse);
    }`}`}
    var e = skies * skies * ${MOST.sky}; let e2 = lows * lows * ${MOST.low};
    // Wide light finds its way everywhere, and off the pale deck back up: as with the glow, deepen it so that shapes read.
    e = vec4f(e.xyz * min(pow(e.xyz * 1.5 + 0.02, vec3f(mix(0.85, 0.45, snow))), vec3f(1.3)), e.w);
    // Where light comes from decides what the grain does with it.
    var lean = vec4f(1.0); var hollow = 1.0;
${detail ? `
    if (close > 0.0) {
      hollow = mix(1.0, clamp(1.0 + mix(1.6, 1.1, snow) * tall, 0.45, 1.3), close);
      let soft = mix(0.25, 0.45, snow);
      let ways = mat4x3f(vec3f(side * 0.97, 0.24, 0.0), vec3f(-side * 0.97, 0.24, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(side * 0.62, -0.78, 0.0));
      lean = mix(lean, clamp((max(m * ways, vec4f(0.0)) + soft) / (max(n * ways, vec4f(0.0)) + soft), vec4f(0.3), vec4f(2.2)), close);
    }` : ''}
    let east = tint(other.x, ${ink('east')}, inks, inkS); let west = tint(other.x, ${ink('west')}, inks, inkS);
    var sum = select(west, east, side > 0.0) * e.x * lean.x + select(east, west, side > 0.0) * e.y * lean.y
      + tint(other.x, ${ink('high')}, inks, inkS) * e.z * lean.z + tint(other.x, ${ink('below')}, inks, inkS) * e2.y * lean.w;
    sum *= other.z;
    if (burning > 0.0) {
      // Bays run from post to post; a lion stands between two of them.
      let k = floor(q.z * ${(1 / BAY).toFixed(8)} - select(${(0.5 - 0.155 / BAY).toFixed(6)}, 0.0, lion > 0.5)); let along = q.z - (k + 0.5) * ${BAY.toFixed(8)};
      let next = select(mix(fireAt(k - 1.0, side, fires), fireAt(k + 1.0, side, fires), smoothstep(0.9, 1.5, along)), fireAt(k - 1.0, side, fires), lion > 0.5);
      // On the bridge overhead everything stands on its head.
      let up = select(q.y, 2.0 * above - p.y - deckH(p.z), above > 0.0 && p.y > above);
      let o = vec3f(p.x - side * ${FIRE_X.toFixed(3)}, up - ${FIRE_Y.toFixed(3)}, along - ${(BAY / 2).toFixed(6)});
      let o2 = vec3f(o.xy, min(abs(o.z + ${BAY.toFixed(6)}), select(abs(o.z - ${BAY.toFixed(6)}), 99.0, lion > 0.5)));
      let d = max(dot(o, o), 0.02);
      var warm = fireAt(k, side, fires) * e.w / d;
${detail ? `
      let l = -o / sqrt(d); let soft = mix(0.25, 0.45, snow);
      warm *= mix(1.0, clamp((max(dot(m, l), 0.0) + soft) / (max(dot(n, l), 0.0) + soft), 0.3, 2.2), close);` : ''}
      sum += ${FIRE_HUE} * (warm + next * e2.x / max(dot(o2, o2), 0.02));
    }
    // The first picture is sharper than these: what it has darker or brighter than its surroundings is carving, whatever the light.
    let carving = pow(clamp(held.g / max(broad, 0.03), 0.45, 1.5), mix(1.1, 0.5, snow));
    stone += albedo * sum * hollow * carving * power;
    // Seen along its surface, frosted stone passes on what glows behind it: an edge of light
    // round a lion that stands against a low sky or the ice. The railing would only show it on every ridge of its snow.
    if (lion > 0.5) {
      let sight = normalize(p - eye); let rim = pow(1.0 - clamp(-dot(n, sight), 0.0, 1.0), 5.0) * smoothstep(-0.1, 0.55, sight.x * side) * smoothstep(0.04, 0.4, e.x) * smoothstep(1.2, 1.27, q.y);
      stone += rim * (tint(other.x, ${ink('below')}, inks, inkS) * smoothstep(2.4, 0.8, q.y) * 0.11 + select(west, east, side > 0.0) * 0.5) * power * other.z;
    }
  }
  // The drift along the railing's foot belongs to the deck: it takes the deck's light, and is as bare as the strip beside it.
  let meet = smoothstep(3.3, 3.26, abs(p.x)) * smoothstep(0.128, 0.105, q.y);
  // Snow on the low step behind it lies in the same shade, not in the open like the snow on the handrail.
  let low = snow * smoothstep(3.37, 3.32, abs(p.x)) * smoothstep(0.24, 0.18, q.y);
  if (max(meet, low) <= 0.0) { return stone; }
  let worn = textureSampleLevel(noise, noiseS, q * 3.35 + 0.37, 0.0).r;
  var deckE = vec2f(0.0);
  if (lamp.r + air.b > 0.0) { deckE = deckLight(p.xz, m, vec2f(0.0), dx, dy, sides, sidesS); }
  let ground = mix(vec3f(0.2, 0.19, 0.175), vec3f(0.88, 0.87, 0.85), smoothstep(0.0, 0.5, settled(p.xz, 0.0))) * (0.45 + 0.8 * worn);
  var falls = (lamp * deckE.x + air * ambient * deckE.y) * power;
  var rest = vec3f(0.0); var dusted = 1.0;
  if (other.w < 0.0) { falls = (tint(other.x, ${ink('faint')}, inks, inkS) * other.z * deckE.x + air * ambient * deckE.y) * power; }
  if (other.y > 0.0) {
    rest = otherLight(p.xz, m, vec2f(0.0), 0.0, 1.0, dx, dy, other.x, other.z, burning, others, sidesS, fires, inks, inkS) * power;
    // The step is blown half bare, and lies close under the panel: light from the side would make a straight white line of it.
    let thin = textureSampleLevel(noise, noiseS, q * vec3f(0.5, 0.5, 0.33) + 0.53, 0.0).r;
    dusted = mix(0.13, 0.46, smoothstep(0.34, 0.74, 0.6 * thin + 0.2 * worn + 0.2 * textureSampleLevel(noise, noiseS, q * 11.0, 0.0).r + 0.15 * tall));
  }
  return mix(mix(stone, vec3f(0.84, 0.83, 0.81) * (0.9 + 0.2 * worn) * (falls + rest * dusted), low), ground * (falls + rest), meet);
}`, [deckLight, otherLight, deckH, fireAt, settled, skyward, glint, tint]);
    // Read where the stone really is at an edge, not at the pixel's middle, which may lie over some other patch of the texture.
    const at = varying(uv(), 'vCarvedUv').setInterpolation(InterpolationSamplingType.PERSPECTIVE, InterpolationSamplingMode.CENTROID);
    const vertex = varying(attribute('_light', 'vec3'), 'vCarvedLight').setInterpolation(InterpolationSamplingType.PERSPECTIVE, InterpolationSamplingMode.CENTROID);
    const blend = shader<'vec3'>(`
fn blend(at: vec2f, fine: vec3f, coarse: vec3f) -> vec3f {
  let a = length(dpdx(at)) * 2048.0; let b = length(dpdy(at)) * 2048.0;
  return mix(fine, coarse, smoothstep(2.5, 6.0, max(min(a, b), max(a, b) / 8.0)));
}`);
    // The shaded side is lit so evenly that carving fades: push each point away from the average light around it.
    const relief = shader<'vec3'>(`
fn relief(fine: vec3f, broad: vec3f) -> vec3f {
  let lift = clamp(fine.g / max(broad.g, 0.03), 0.7, 1.35);
  return vec3f(fine.r, fine.g * pow(lift, 1.5), fine.b);
}`);
    const map = deckMap(), spill = texture(map), map2 = deckMap(true), others = texture(map2);
    this.owned.push(map, map2);
    // How each stretch has weathered: slow waves along the bridge, a different pair on either side, whole over WRAP.
    const place = varying(shader<'vec2'>(`
fn place(p: vec3f) -> vec2f {
  let z = p.z * ${((2 * Math.PI) / WRAP).toFixed(8)}; let s = sign(p.x);
  return 0.5 + 0.25 * vec2f(sin(z * 173.0 + s + p.y * 2.3) + sin(z * 317.0 + 2.0 * s), sin(z * 211.0 - s + 1.7) + sin(z * 397.0 + 2.6 * s - p.y * 3.1));
}`)({ p: positionWorld }));
    const kinds = new Map<string, ReturnType<typeof carved>>();
    const grit = texture(carvings.grit.stone), powder = texture(carvings.grit.snow);
    const centroid = (name: string) => varying(attribute(name, 'vec4'), `v${name}`).setInterpolation(InterpolationSamplingType.PERSPECTIVE, InterpolationSamplingMode.CENTROID) as unknown as Node<'vec4'>;
    this.balustrade = new Balustrade(carvings, (carving, band, level, lion) => {
      const light = carving?.light, more = carving?.more ? texture(carving.more) : null, from = !more ? 'corners' : level === 'near' ? 'picture' : 'both', key = `${level === 'near'} ${from} ${!!band}`;
      const kind = kinds.get(key) ?? carved(!!band, level === 'near', from);
      kinds.set(key, kind);
      const corners = from === 'picture' ? { skies0: vec4(0), lows0: vec2(0) } : { skies0: centroid('_sky'), lows0: centroid('_low').xy };
      return this.solid(kind({
        p: positionWorld, n0: normalWorld, baked: !light ? vertex : level === 'near' ? relief({ fine: texture(light, at).rgb, broad: vertex }) : blend({ at, fine: texture(light, at).rgb, coarse: vertex }), lamp, air, power, ambient,
        pixel: screenCoordinate.xy, eye: cameraPosition, place, band: uniform(new Vector4(...(band ?? [0, 0, 0, 0]))), noise, noiseS: sampler(noise as never), grit, powder, gritS: sampler(grit), sides: spill, sidesS: sampler(spill),
        other, lion: uniform(lion ? 1 : 0), broad: vertex.y, ...corners, ...(more && { at, more, moreS: sampler(more) }), others, ...fires.lit, burning, above, ...moods.paints,
      }), FrontSide, vertex.z.smoothstep(0.35, 0.65).mul(0.5).add(0.38));
    });
    this.owned.push(this.balustrade, carvings.grit.stone, carvings.grit.snow);
    this.scene.add(this.balustrade.group, this.above);
    this.above.add(this.balustrade.above);
    this.swell.push(this.add(this.lampStrips(), this.solid(shader<'vec3'>(`fn glow(lamp: vec3f, power: f32) -> vec3f { return lamp * power * 26.0; }`)({ lamp, power }))));

    this.deck = new Deck(v, prints, this.shade, wake, fires);
    // Iron, all but black, with coals in it.
    fires.bowls.material = this.solid(shader<'vec3'>(`
fn iron(p: vec3f, own: vec3f, kind: f32, n: vec3f, own_n: vec3f, high: vec3f, air: vec3f, ambient: f32, power: f32, fires: texture_2d<f32>, t: f32, noise: texture_3d<f32>, noiseS: sampler) -> vec3f {
  let burns = fireAt(floor(p.z * ${(1 / BAY).toFixed(8)} - 0.5), sign(p.x), fires);
  let at = own + vec3f(p.z, 0.0, p.z * 0.37);
  let rough = textureSampleLevel(noise, noiseS, at * 7.0, 0.0).x; let fine = textureSampleLevel(noise, noiseS, at * 31.0, 0.0).x - 0.5;
  // The flame stands over the middle: what looks at it is lit by it.
  let to = vec3f(0.0, 0.29, 0.0) - own; let d2 = dot(to, to);
  let facing = max(0.0, (dot(own_n, to) / sqrt(d2) + 0.15) / 1.15);
  let warm = ${FIRE_HUE} * burns * power * facing / (d2 + 0.01);
  if (kind > 1.5) {
    // Coals and burning ends: they glow in their cracks, brighter as a draught goes over them.
    let c = textureSampleLevel(noise, noiseS, at * 14.0 + vec3f(0.0, t * 0.03, 0.0), 0.0).x;
    let ash = smoothstep(0.45, 0.7, rough);
    return vec3f(1.0, 0.2, 0.022) * power * burns * mix(4.5, 0.12, smoothstep(0.38, 0.62, c + 0.25 * fine)) + mix(vec3f(0.02), vec3f(0.3), ash) * warm * 0.3;
  }
  if (kind > 0.5) {
    // Split wood, charred toward the fire.
    let burnt = smoothstep(0.16, 0.08, length(own.xz));
    let bark = mix(vec3f(0.2, 0.13, 0.08) * (0.6 + 0.8 * rough), vec3f(0.012), burnt);
    let edge = burnt * smoothstep(0.12, 0.0, abs(rough - 0.5)) * smoothstep(0.1, 0.05, length(own.xz));
    return bark * (warm + high * (0.6 + 0.4 * n.y) + air * ambient) + vec3f(1.0, 0.22, 0.025) * edge * burns * power * 1.6;
  }
  // Old iron: black where the fire has been at it, rust where the wet has, and a little snow on whatever looks up away from the heat.
  let rust = smoothstep(0.48, 0.66, rough + 0.4 * fine) * smoothstep(0.2, 0.1, own.y);
  let snow = smoothstep(0.75, 0.95, n.y + 0.5 * fine) * smoothstep(0.06, 0.03, own.y);
  let metal = mix(mix(vec3f(0.035, 0.033, 0.032), vec3f(0.17, 0.07, 0.03), rust) * (0.8 + 0.8 * fine), vec3f(0.8), snow);
  let hot = smoothstep(0.19, 0.216, own.y) * (0.6 + 0.8 * rough);
  return metal * (high * (0.6 + 0.4 * n.y) + air * ambient + warm + ${FIRE_HUE} * burns * power * (1.6 + 1.6 * max(0.0, -n.y))) + ${FIRE_HUE} * burns * power * hot * 0.5;
}`, [fireAt])({ p: positionWorld, own: positionGeometry, kind: varying(attribute('kind', 'float')), n: normalWorld, own_n: varying(normalGeometry), high: here(INKS.indexOf('high')), air, ambient, power, ...fires.lit, t: v.clock, noise, noiseS: sampler(noise as never) }), DoubleSide, 0.1);
    this.scene.add(fires.bowls);
    fires.twins.material = fires.bowls.material;
    this.balustrade.above.add(fires.twins);
    // The other bridge's lamps, and its deck: too far up for more than its shape and shade.
    const strips = new Mesh(this.swell[0].geometry, this.swell[0].material), floor = new Mesh(this.deck.mesh.geometry, this.solid(shader<'vec3'>(`
fn overhead(p: vec3f, air: vec3f, high: vec3f, power: f32, ambient: f32, burning: f32, fires: texture_2d<f32>) -> vec3f {
  var sum = (air * ambient * 0.4 + high * 0.3) * mix(0.15, 1.0, smoothstep(3.2, 2.2, abs(p.x)));
  if (burning > 0.0) { sum += ${FIRE_HUE} * fireLight(p.xz, vec3f(0.0, 1.0, 0.0), vec2f(0.0), 0.0, fires) * 0.8; }
  return sum * power;
}`.replace('${FIRE_HUE}', FIRE_HUE), [fireLight])({ p: positionWorld, air, high: varying(here(INKS.indexOf('high'))), power, ambient, burning, ...fires.lit })));
    strips.frustumCulled = floor.frustumCulled = false;
    this.over.add(strips, floor);
    this.over.scale.y = -1;
    this.above.add(this.over);
    this.owned.push(this.deck);
    this.scene.add(this.deck.mesh);

    // The bridge's flank down to the ice, and the frozen lake lit through the arches.
    const flank: number[] = [], fi: number[] = [];
    for (const s of [-1, 1]) for (let j = 0; j <= 360; j++) {
      const z = (j / 360 - 0.5) * SWELL * 3, h = deckHeight(z), a = flank.length / 3;
      flank.push(s * 4.0, h - 0.2, z, s * 5.4, LAKE_Y, z);
      if (j < 360) fi.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
    const sides = new BufferGeometry();
    sides.setAttribute('position', new BufferAttribute(new Float32Array(flank), 3));
    sides.setIndex(fi);
    sides.computeVertexNormals();
    sides.setAttribute('kind', new BufferAttribute(new Float32Array(flank.length / 3), 1));
    const L = 260, ice = new BufferGeometry();
    ice.setAttribute('position', new BufferAttribute(new Float32Array([-L, LAKE_Y, -L, L, LAKE_Y, -L, -L, LAKE_Y, L, L, LAKE_Y, L]), 3));
    ice.setAttribute('normal', new BufferAttribute(new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), 3));
    ice.setIndex([0, 2, 1, 1, 2, 3]);
    this.owned.push(sides, ice);
    this.swell.push(this.add(sides, stone), this.add(ice, this.solid(shader<'vec3'>(`
fn lake(p: vec3f, eye: vec3f, lamp: vec3f, air: vec3f, power: f32, ambient: f32, below: vec3f, hue: vec3f, glow: vec4f, noise: texture_3d<f32>, noiseS: sampler) -> vec3f {
  let out = max(0.0, abs(p.x) - 5.2);
  let arch = 0.5 + 0.5 * cos(p.z * ${((2 * Math.PI * 17) / SWELL).toFixed(6)});
  let through = pow(arch, 1.0 + 3.0 * exp(-out * 0.2)) * exp(-out * 0.16);
  // Black water with a skin of new ice: only thin rafts of it have caught any snow.
  let rafts = smoothstep(0.52, 0.72, textureSampleLevel(noise, noiseS, p * 0.065, 0.0).x * 0.65 + textureSampleLevel(noise, noiseS, p * 0.335, 0.0).x * 0.35);
  let albedo = mix(vec3f(0.025), vec3f(0.3), rafts * 0.8);
  let ripple = vec2f(textureSampleLevel(noise, noiseS, p * 0.2, 0.0).x, textureSampleLevel(noise, noiseS, p * 0.5 + 0.4, 0.0).x) - 0.5;
  // Lit from under the ice: it shows where nothing lies on it, brightest by the bridge, and along the cracks.
  var from_ = vec3f(0.0);
  if (glow.z > 0.0) {
    let crack = 1.0 - smoothstep(0.0, 0.05, abs(textureSampleLevel(noise, noiseS, p * 0.11 + 0.2, 0.0).x - 0.5));
    from_ = below * power * exp(-max(0.0, abs(p.x) - ${ICE_FROM.toFixed(2)}) / ${ICE_FADE.toFixed(1)}) * (0.75 + 0.9 * crack) * mix(1.0, 0.3, rafts) * (0.75 + ripple.x + ripple.y);
  }
  // A low sky lies in smooth ice as it does above it.
  if (glow.y != 0.0) {
    let v = normalize(p - eye); let back = vec3f(v.x + ripple.x * 0.12, -v.y, v.z + ripple.y * 0.12);
    from_ += hue * power * abs(glow.y) * lowSky(back, sign(glow.y)) * mix(0.03 + 0.97 * pow(1.0 - clamp(-v.y, 0.0, 1.0), 5.0), 0.3, rafts);
  }
  return from_ + albedo * (lamp * through * power * 0.5 + air * ambient * 0.8 * exp(-out * 0.03)) + shoreMirror(p, eye, ripple) * (1.0 - 0.85 * rafts) * SHINE;
}`.replace('SHINE', SHINE.toFixed(1)), [shoreMirror, lowSky])({ below: here(INKS.indexOf('below')), hue: here(INKS.indexOf('air')), glow: ink4({ mood, row: INKS.indexOf('glow'), ...moods.paints }), p: positionWorld, eye: cameraPosition, lamp: here(0), air: here(INKS.indexOf('spill')), power, ambient, noise, noiseS: sampler(noise as never) }), DoubleSide, 0.3)));

    const shore: number[] = [], si: number[] = [];
    for (const s of [-1, 1]) {
      const a = shore.length / 3;
      for (const z of [-L, L]) shore.push(s * SHORE_X, LAKE_Y, z, s * SHORE_X, LAKE_Y + SHORE_TALL, z);
      si.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
    const banks = new BufferGeometry(), lights = new NodeMaterial();
    banks.setAttribute('position', new BufferAttribute(new Float32Array(shore), 3));
    banks.setIndex(si);
    // Added to the sky behind: what is dark there stays as open as it was.
    lights.fragmentNode = vec4(shoreLight({ y: positionWorld.y.sub(LAKE_Y), z: positionWorld.z, side: positionWorld.x.sign(), soft: vec2(0.42, 0.34) }).mul(SHINE) as never, 0);
    lights.side = DoubleSide; lights.transparent = true; lights.depthWrite = false;
    lights.blending = CustomBlending; lights.blendSrc = lights.blendDst = OneFactor;
    this.owned.push(banks, lights);
    this.swell.push(this.add(banks, lights));
  }

  /** Colour, and in alpha how much light survives the air from here: it averages correctly at multisampled edges. */
  private solid(color: Node<'vec3'>, side: Side = DoubleSide, white: number | Node<'float'> = 0.6): NodeMaterial {
    const m = new NodeMaterial();
    const clear = shader<'float'>(`fn clear(p: vec3f, eye: vec3f) -> f32 { return exp(-0.02 * distance(p, eye)); }`);
    const storm = stormLight({ p: positionWorld, n: normalWorld, ...this.view.storm.lit, shade: stormShade({ p: positionWorld, n: normalWorld, ...this.view.storm.lit, ...this.shade.place, pixel: screenCoordinate.xy }) }).mul(white);
    m.fragmentNode = vec4(color.add(storm) as never, clear({ p: positionWorld, eye: cameraPosition }));
    m.side = side;
    this.owned.push(m);
    return m;
  }

  private add(g: BufferGeometry, m: NodeMaterial): Mesh {
    const mesh = new Mesh(g, m);
    this.scene.add(mesh);
    return mesh;
  }

  /** The light itself: a slim lit band lying on the ledge outside each railing. */
  private lampStrips(): BufferGeometry {
    const pos: number[] = [], idx: number[] = [], N = 360;
    for (const s of [-1, 1]) for (let j = 0; j <= N; j++) {
      const z = (j / N - 0.5) * SWELL * 3, y = deckHeight(z) + LAMP_Y, a = pos.length / 3;
      pos.push(s * (LAMP_X - 0.022), y, z, s * (LAMP_X + 0.022), y, z);
      if (j < N) idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
    g.setIndex(idx);
    this.owned.push(g);
    return g;
  }

  /** The shade lightning is about to throw, from where its light comes. */
  gather(renderer: WebGPURenderer, eye: Vector3, source: Vector4): void { this.shade.draw(renderer, eye, source, (b, side) => this.balustrade.turned(b, side)); }

  set heedful(on: boolean) { this.balustrade.heedful = on; }
  shift(z: number): void { this.balustrade.shift(z); }

  /** Lay the repeating bridge out around the eye. */
  follow(eye: Vector3, camera: PerspectiveCamera): void {
    const z = eye.z;
    this.deck.follow(z);
    // The first frame draws it out of sight, so that its shaders are ready.
    const mirror = this.mirror || (this.drawn ? 0 : 5000);
    this.drawn = true;
    this.balustrade.above.visible = this.above.visible = mirror > 0;
    this.balustrade.above.position.y = this.over.position.y = 2 * mirror;
    this.balustrade.follow(eye, camera);
    const here = Math.round(z / SWELL) * SWELL;
    for (const m of this.swell) m.position.z = here;
    this.over.position.z = here;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
