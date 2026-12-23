import { BufferAttribute, BufferGeometry, DoubleSide, InterpolationSamplingMode, InterpolationSamplingType, Mesh, NodeMaterial, type Node, Scene, Vector4 } from 'three/webgpu';
import { attribute, cameraPosition, normalWorld, positionWorld, screenCoordinate, texture, uniform, uv, varying, vec4 } from 'three/tsl';
import { shader } from '../../core/shader';
import { Deck } from './deck';
import type { PrintMaps } from './footprints';
import { LAKE_Y, LAMP_X, LAMP_Y, SWELL, deckHeight } from './layout';
import { deckH, deckLight, surfaceLight } from './light';
import { Balustrade, type Carvings } from './carvings';
import type { View } from './view';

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
  private deck: Deck;
  private balustrade: Balustrade;
  private owned: { dispose(): void }[] = [];

  constructor(v: View, prints: PrintMaps, carvings: Carvings) {
    const { lamp, power, ambient } = v;
    const stone = this.solid(shader<'vec3'>(`
fn stone(p: vec3f, n0: vec3f, kind: f32, lamp: vec3f, power: f32, ambient: f32) -> vec3f {
  if (kind > 1.5) { return lamp * power * 26.0; }
  let snow = clamp(kind, 0.0, 1.0);
  let near = grain(p * 90.0) - 0.5;
  let worn = grain(p * 7.0) * 0.6 + grain(p * 23.0) * 0.4;
  let n = normalize(n0 + (vec3f(grain(p * 60.0), grain(p * 60.0 + 17.0), grain(p * 60.0 + 41.0)) - 0.5) * mix(0.1, 0.16, snow));
  let e = surfaceLight(p, n, snow * 0.55);
  // Weathered marble: greyer in the hollows, streaked by run-off.
  let marble = vec3f(0.6, 0.57, 0.52) * (0.62 + 0.55 * worn + 0.12 * near);
  let albedo = mix(marble, vec3f(0.9, 0.89, 0.87) * (0.96 + 0.08 * near), snow);
  return albedo * lamp * (e.x * power * 1.0 + e.y * ambient * 0.8);
}`, [grain, surfaceLight])({ p: positionWorld, n0: normalWorld, kind: varying(attribute('kind', 'float')), lamp, power, ambient }));
    // Carvings arrive with their light baked in: red from the lamps, green from the bright air, blue is snow. See tools/lions/bake.py.
    const carved = shader<'vec3'>(`
fn carved(p: vec3f, n0: vec3f, baked: vec3f, lamp: vec3f, power: f32, ambient: f32, pixel: vec2f, eye: vec3f, band: vec4f) -> vec3f {
  // Where two levels of detail meet, each draws the pixels the other leaves out, more and more of them over a few metres.
  let away = abs(p.z - eye.z);
  let pick = fract(52.9829189 * fract(dot(floor(pixel), vec2f(0.06711056, 0.00583715))));
  // A hair of overlap: a pixel both leave out is a hole with a lamp behind it.
  if (pick >= smoothstep(band.x, band.y, away + 0.08) || pick < smoothstep(band.z, band.w, away)) { discard; }
  // Kept in range: a value run wild on one pixel at an edge blooms into a flash across the frame.
  let held = clamp(baked, vec3f(0.0), vec3f(1.0));
  let light = held.rg * held.rg * vec2f(4.0, 1.6);
  let snow = smoothstep(0.25, 0.7, held.b);
  let fine = grain(p * 420.0) - 0.5;
  let worn = grain(p * 9.0) * 0.55 + grain(p * 31.0) * 0.45;
  let marble = vec3f(0.6, 0.57, 0.52) * (0.6 + 0.6 * worn + 0.16 * fine);
  let albedo = mix(marble, vec3f(0.9, 0.89, 0.87) * (0.96 + 0.1 * fine), snow);
  // The glow's own shading is gentle: deepen it so the carving reads, and let snow pass on the light it takes in.
  let glow = light.y * pow(light.y / 0.3 + 0.02, 0.9) * mix(1.0, 1.9 + 1.3 * clamp(n0.y, 0.0, 1.0), snow);
  let stone = albedo * lamp * (light.x * power * 3.2 + glow * ambient * 2.5);
  // The drift along the railing's foot is the deck's own snow: it takes the deck's light where the two meet.
  let deck = vec3f(0.88, 0.87, 0.85) * (0.94 + 0.12 * grain(p * 60.0)) * lamp * ambient * power * deckLight(p.x, normalize(n0), vec3f(1.0));
  let meet = snow * smoothstep(3.27, 3.12, abs(p.x)) * smoothstep(0.3, 0.12, p.y - deckH(p.z));
  return mix(stone, deck, meet);
}`, [grain, deckLight, deckH]);
    // Read where the stone really is at an edge, not at the pixel's middle, which may lie over some other patch of the texture.
    const at = varying(uv(), 'vCarvedUv').setInterpolation(InterpolationSamplingType.PERSPECTIVE, InterpolationSamplingMode.CENTROID);
    const vertex = varying(attribute('_light', 'vec3'), 'vCarvedLight').setInterpolation(InterpolationSamplingType.PERSPECTIVE, InterpolationSamplingMode.CENTROID);
    const blend = shader<'vec3'>(`
fn blend(at: vec2f, fine: vec3f, coarse: vec3f) -> vec3f {
  let a = length(dpdx(at)) * 2048.0; let b = length(dpdy(at)) * 2048.0;
  return mix(fine, coarse, smoothstep(2.5, 6.0, max(min(a, b), max(a, b) / 8.0)));
}`);
    this.balustrade = new Balustrade(carvings, (light, band, level) => this.solid(carved({
      p: positionWorld, n0: normalWorld, baked: !light ? vertex : level === 'near' ? texture(light, at).rgb : blend({ at, fine: texture(light, at).rgb, coarse: vertex }), lamp, power, ambient,
      pixel: screenCoordinate.xy, eye: cameraPosition, band: uniform(new Vector4(...band)),
    })));
    this.owned.push(this.balustrade);
    this.scene.add(this.balustrade.group);
    this.swell.push(this.add(this.lampStrips(), this.solid(shader<'vec3'>(`fn glow(lamp: vec3f, power: f32) -> vec3f { return lamp * power * 26.0; }`)({ lamp, power }))));

    this.deck = new Deck(v, prints);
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
fn lake(p: vec3f, lamp: vec3f, power: f32, ambient: f32) -> vec3f {
  let out = max(0.0, abs(p.x) - 5.2);
  let arch = 0.5 + 0.5 * cos(p.z * ${((2 * Math.PI * 17) / SWELL).toFixed(6)});
  let through = pow(arch, 1.0 + 3.0 * exp(-out * 0.2)) * exp(-out * 0.16);
  // Black water with a skin of new ice: only thin rafts of it have caught any snow.
  let rafts = smoothstep(0.52, 0.72, grain(p * 0.35) * 0.65 + grain(p * 1.7) * 0.35);
  let albedo = mix(vec3f(0.025), vec3f(0.3), rafts * 0.8);
  return albedo * lamp * (through * power * 0.5 + ambient * 0.8 * exp(-out * 0.03));
}`, [grain])({ p: positionWorld, lamp, power, ambient }))));
  }

  /** Colour, and in alpha how much light survives the air from here: it averages correctly at multisampled edges. */
  private solid(color: Node<'vec3'>): NodeMaterial {
    const m = new NodeMaterial();
    const clear = shader<'float'>(`fn clear(p: vec3f, eye: vec3f) -> f32 { return exp(-0.02 * distance(p, eye)); }`);
    m.fragmentNode = vec4(color as never, clear({ p: positionWorld, eye: cameraPosition }));
    m.side = DoubleSide;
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

  /** Lay the repeating bridge out around the eye. */
  follow(z: number): void {
    this.deck.follow(z);
    this.balustrade.follow(z);
    const here = Math.round(z / SWELL) * SWELL;
    for (const m of this.swell) m.position.z = here;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
