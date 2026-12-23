import { BufferAttribute, BufferGeometry, CustomBlending, type Data3DTexture, DoubleSide, FrontSide, Group, InterpolationSamplingMode, InterpolationSamplingType, Mesh, type Node, NodeMaterial, OneFactor, type PerspectiveCamera, Scene, type Side, type Vector3, Vector4, type WebGPURenderer } from 'three/webgpu';
import { attribute, cameraPosition, normalWorld, positionWorld, sampler, screenCoordinate, texture, texture3D, uniform, uv, varying, vec2, vec4 } from 'three/tsl';
import { shader } from '../../core/shader';
import { Deck } from './deck';
import type { PrintMaps } from './footprints';
import { LAKE_Y, LAMP_X, LAMP_Y, SWELL, deckHeight } from './layout';
import { deckH, deckLight, deckMap, settled, surfaceLight } from './light';
import { Balustrade, type Carvings } from './carvings';
import { moodAt, tint } from './moods';
import { Shade, stormShade } from './shade';
import { SHORE_TALL, SHORE_X, shoreLight, shoreMirror } from './shore';
import { awake } from './strange';
import { stormLight } from './storm';
import type { View } from './view';

/** Brightness of the lights across the lake, before the air between takes most of it. */
const SHINE = 3.4;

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

  constructor(private view: View, prints: PrintMaps, carvings: Carvings, cloud: Data3DTexture, wake: Node<'vec3'>) {
    const v = view, noise = texture3D(cloud);
    this.shade = new Shade(carvings);
    this.owned.push(this.shade);
    const { moods, power, ambient } = v;
    // The lamps' colour, and the glowing air's, where a point stands.
    const mood = moodAt({ z: positionWorld.z, ...moods.place }), here = (row: number) => tint({ mood, row, ...moods.paints }).mul(awake({ z: positionWorld.z, wake })), lamp = varying(here(0)), air = varying(here(1));
    const stone = this.solid(shader<'vec3'>(`
fn stone(p: vec3f, n0: vec3f, kind: f32, lamp: vec3f, air: vec3f, power: f32, ambient: f32) -> vec3f {
  if (kind > 1.5) { return lamp * power * 26.0; }
  let snow = clamp(kind, 0.0, 1.0);
  let near = grain(p * 90.0) - 0.5;
  let worn = grain(p * 7.0) * 0.6 + grain(p * 23.0) * 0.4;
  let n = normalize(n0 + (vec3f(grain(p * 60.0), grain(p * 60.0 + 17.0), grain(p * 60.0 + 41.0)) - 0.5) * mix(0.1, 0.16, snow));
  let e = surfaceLight(p, n, snow * 0.55);
  // Weathered marble: greyer in the hollows, streaked by run-off.
  let marble = vec3f(0.6, 0.57, 0.52) * (0.62 + 0.55 * worn + 0.12 * near);
  let albedo = mix(marble, vec3f(0.9, 0.89, 0.87) * (0.96 + 0.08 * near), snow);
  return albedo * (lamp * e.x * power * 1.0 + air * e.y * ambient * 0.8);
}`, [grain, surfaceLight])({ p: positionWorld, n0: normalWorld, kind: varying(attribute('kind', 'float')), lamp, air, power, ambient }));
    // Carvings arrive with their light baked in: red from the lamps, green from the bright air, blue is snow. See tools/lions/bake.py.
    const carved = (melting: boolean) => shader<'vec3'>(`
fn carved(p: vec3f, n0: vec3f, baked: vec3f, lamp: vec3f, air: vec3f, power: f32, ambient: f32, pixel: vec2f, eye: vec3f, band: vec4f, noise: texture_3d<f32>, noiseS: sampler, sides: texture_2d<f32>, sidesS: sampler) -> vec3f {
${melting ? `
  // Where two levels of detail meet, each draws the pixels the other leaves out, more and more of them over a few metres.
  let away = abs(p.z - eye.z);
  let pick = fract(52.9829189 * fract(dot(floor(pixel), vec2f(0.06711056, 0.00583715))));
  // A hair of overlap: a pixel both leave out is a hole with a lamp behind it.
  if (pick >= smoothstep(band.x, band.y, away + 0.08) || pick < smoothstep(band.z, band.w, away)) { discard; }` : ''}
  // Kept in range: a value run wild on one pixel at an edge blooms into a flash across the frame.
  let held = clamp(baked, vec3f(0.0), vec3f(1.0));
  let light = held.rg * held.rg * vec2f(4.0, 1.6);
  let snow = smoothstep(0.25, 0.7, held.b);
  // Old white marble: cloudy, with grey veins, rust where iron bled, dark runs below ledges and grime in the hollows.
  let q = vec3f(p.x, p.y - deckH(p.z), p.z);
  let cloudy = textureSampleLevel(noise, noiseS, q * 0.65, 0.0).r;
  let worn = textureSampleLevel(noise, noiseS, q * 3.35 + 0.37, 0.0).r;
  let streak = textureSampleLevel(noise, noiseS, q * vec3f(2.1, 0.16, 2.1) + 0.71, 0.0).r;
  let fine = textureSampleLevel(noise, noiseS, q * 13.35, 0.0).r - 0.5;
  let vein = pow(max(0.0, 1.0 - abs(2.0 * textureSampleLevel(noise, noiseS, q * vec3f(0.7, 1.1, 0.4) + 0.09 * worn, 0.0).r - 1.0)), 12.0) * smoothstep(0.35, 0.65, cloudy);
  let run = smoothstep(0.52, 0.85, streak) * (1.0 - smoothstep(0.2, 0.75, abs(n0.y)));
  let grime = smoothstep(0.32, 0.06, held.g * held.g * 1.6);
  var marble = vec3f(0.62, 0.59, 0.54) * (0.62 + 0.36 * cloudy + 0.26 * worn + 0.16 * fine);
  marble = mix(marble, marble * vec3f(0.6, 0.63, 0.68), 0.75 * vein);
  marble = mix(marble, marble * vec3f(0.6, 0.55, 0.48), 0.6 * run + 0.4 * grime);
  marble = mix(marble, marble * vec3f(1.12, 0.86, 0.6), 0.5 * smoothstep(0.72, 0.95, cloudy));
  let albedo = mix(marble, vec3f(0.9, 0.89, 0.87) * (0.96 + 0.1 * fine), snow);
  // The glow's own shading is gentle: deepen it so the carving reads, and let snow pass on the light it takes in.
  let glow = light.y * pow(light.y / 0.3 + 0.02, 0.9) * mix(0.5, 1.9 + 1.3 * clamp(n0.y, 0.0, 1.0), snow);
  let stone = albedo * (lamp * light.x * power * 3.2 + air * glow * ambient * 2.5);
  // The drift along the railing's foot belongs to the deck: it takes the deck's light, and is as bare as the strip beside it.
  let deckE = deckLight(p.xz, normalize(n0), vec2f(0.0), dpdx(p.xz), dpdy(p.xz), sides, sidesS);
  let ground = mix(vec3f(0.2, 0.19, 0.175), vec3f(0.88, 0.87, 0.85), smoothstep(0.0, 0.5, settled(p.xz, 0.0))) * (0.45 + 0.8 * worn);
  let deck = ground * (lamp * deckE.x + air * ambient * deckE.y) * power;
  let meet = smoothstep(3.3, 3.26, abs(p.x)) * smoothstep(0.128, 0.105, p.y - deckH(p.z));
  // Snow on the low step behind it lies in the same shade, not in the open like the snow on the handrail.
  let low = snow * smoothstep(3.37, 3.32, abs(p.x)) * smoothstep(0.24, 0.18, p.y - deckH(p.z));
  let shelf = vec3f(0.84, 0.83, 0.81) * (0.9 + 0.2 * worn) * (lamp * deckE.x + air * ambient * deckE.y) * power;
  return mix(mix(stone, shelf, low), deck, meet);
}`, [deckLight, deckH, settled]);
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
    const map = deckMap(), spill = texture(map);
    this.owned.push(map);
    const kinds = [carved(false), carved(true)];
    this.balustrade = new Balustrade(carvings, (light, band, level) => this.solid(kinds[band ? 1 : 0]({
      p: positionWorld, n0: normalWorld, baked: !light ? vertex : level === 'near' ? relief({ fine: texture(light, at).rgb, broad: vertex }) : blend({ at, fine: texture(light, at).rgb, coarse: vertex }), lamp, air, power, ambient,
      pixel: screenCoordinate.xy, eye: cameraPosition, band: uniform(new Vector4(...(band ?? [0, 0, 0, 0]))), noise, noiseS: sampler(noise as never), sides: spill, sidesS: sampler(spill),
    }), FrontSide));
    this.owned.push(this.balustrade);
    this.scene.add(this.balustrade.group, this.above);
    this.above.add(this.balustrade.above);
    this.swell.push(this.add(this.lampStrips(), this.solid(shader<'vec3'>(`fn glow(lamp: vec3f, power: f32) -> vec3f { return lamp * power * 26.0; }`)({ lamp, power }))));

    this.deck = new Deck(v, prints, this.shade, wake);
    // The other bridge's lamps, and its deck: too far up for more than its shape and shade.
    const strips = new Mesh(this.swell[0].geometry, this.swell[0].material), floor = new Mesh(this.deck.mesh.geometry, this.solid(shader<'vec3'>(`
fn overhead(p: vec3f, air: vec3f, power: f32, ambient: f32) -> vec3f { return air * ambient * power * mix(0.06, 0.4, smoothstep(3.2, 2.2, abs(p.x))); }`)({ p: positionWorld, air, power, ambient })));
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
fn lake(p: vec3f, eye: vec3f, lamp: vec3f, air: vec3f, power: f32, ambient: f32, noise: texture_3d<f32>, noiseS: sampler) -> vec3f {
  let out = max(0.0, abs(p.x) - 5.2);
  let arch = 0.5 + 0.5 * cos(p.z * ${((2 * Math.PI * 17) / SWELL).toFixed(6)});
  let through = pow(arch, 1.0 + 3.0 * exp(-out * 0.2)) * exp(-out * 0.16);
  // Black water with a skin of new ice: only thin rafts of it have caught any snow.
  let rafts = smoothstep(0.52, 0.72, textureSampleLevel(noise, noiseS, p * 0.065, 0.0).x * 0.65 + textureSampleLevel(noise, noiseS, p * 0.335, 0.0).x * 0.35);
  let albedo = mix(vec3f(0.025), vec3f(0.3), rafts * 0.8);
  let ripple = vec2f(textureSampleLevel(noise, noiseS, p * 0.2, 0.0).x, textureSampleLevel(noise, noiseS, p * 0.5 + 0.4, 0.0).x) - 0.5;
  return albedo * (lamp * through * power * 0.5 + air * ambient * 0.8 * exp(-out * 0.03)) + shoreMirror(p, eye, ripple) * (1.0 - 0.85 * rafts) * SHINE;
}`.replace('SHINE', SHINE.toFixed(1)), [shoreMirror])({ p: positionWorld, eye: cameraPosition, lamp: here(0), air: here(1), power, ambient, noise, noiseS: sampler(noise as never) }), DoubleSide, 0.3)));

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
  private solid(color: Node<'vec3'>, side: Side = DoubleSide, white = 0.6): NodeMaterial {
    const m = new NodeMaterial();
    const clear = shader<'float'>(`fn clear(p: vec3f, eye: vec3f) -> f32 { return exp(-0.02 * distance(p, eye)); }`);
    const storm = stormLight({ n: normalWorld, ...this.view.storm.lit, shade: stormShade({ p: positionWorld, n: normalWorld, flash: this.view.storm.flash, ...this.shade.place, pixel: screenCoordinate.xy }) }).mul(white);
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

  /** The shade lightning is about to throw. */
  gather(renderer: WebGPURenderer, eye: Vector3, toward: Vector3): void { this.shade.draw(renderer, eye, toward, (b, side) => this.balustrade.turned(b, side)); }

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
