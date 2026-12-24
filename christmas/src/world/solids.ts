import { DataTexture, Box3, BufferAttribute, BufferGeometry, CustomBlending, DoubleSide, type Frustum, InstancedBufferGeometry, Mesh, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, Scene, type Texture, Vector3, ZeroFactor } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, sampler, screenCoordinate, texture, uniform, varyingProperty, wgsl } from 'three/tsl';
import { shader } from '../core/shader';
import type { Model, Part, World } from './data';
import { keen } from './bulbs';
import { Covered, covering, melts } from './cover';
import { DISTANCE } from './haze';
import { D, REACH, W, way } from './layout';
import { type Light, airAt, heaven } from './light';
import type { Power } from './power';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never;
const f = (n: number) => n.toFixed(6);
/** Over how many metres the near version of a house or a yard dissolves into the far one. */
const MELT = 5;
/** Metres over which a thing goes at the end of what is drawn. */
export const FADE = 24;

/** The shapes of one level of a model, as the card wants them. */
export function shapeOf(m: Model, level: string, instanced = false): BufferGeometry {
  const g = instanced ? new InstancedBufferGeometry() : new BufferGeometry(), c = m.crate, put = (name: string, key: string, normalized: boolean) => g.setAttribute(name, new BufferAttribute(c.get<Uint16Array>(`${level}_${key}`), 4, normalized));
  put('place', 'place', false); put('coords', 'uv', true); put('normal', 'nrm', true); put('tint', 'tint', true);
  if (c.has(`${level}_glow`)) { put('glow', 'glow', true); put('glow2', 'glow2', true); }
  g.setIndex(new BufferAttribute(c.get<Uint16Array>(`${level}_index`), 1));
  // three asks every shape for this one, though nothing here reads it.
  g.setAttribute('position', g.getAttribute('place'));
  return g;
}

/** One look at any material in the palette: its colour and relief, laid on by its own coordinates. */
const stuffAt = `
struct Stuff { albedo: vec3f, n: vec3f, rough: f32, kind: f32 };
fn stuffAt(mat: f32, tile: vec2f, tx: vec2f, ty: vec2f, n0: vec3f, px: vec3f, py: vec3f, tint: vec4f, colour: texture_2d_array<f32>, relief: texture_2d_array<f32>, smp: sampler) -> Stuff {
  let layer = i32(mat + 0.5); let s = PALETTE[layer];
  let uv = tile / s.x; let dx = tx / s.x; let dy = ty / s.x;
  // Pictures have their top row first; the surface's own coordinates run up.
  const over = vec2f(1.0, -1.0);
  let c = textureSampleGrad(colour, smp, uv * over, layer, dx * over, dy * over).rgb; let r = textureSampleGrad(relief, smp, uv * over, layer, dx * over, dy * over).rgb;
  // The surface's own two ways, from how its coordinates run over it.
  let across = cross(py, n0) * dx.x + cross(n0, px) * dy.x; let along = cross(py, n0) * dx.y + cross(n0, px) * dy.y;
  let k = inverseSqrt(max(max(dot(across, across), dot(along, along)), 1e-20));
  // Snow lies loose: its grain stands out more than its picture has it.
  let o = clamp((r.xy * 2.0 - 1.0) * select(1.0, 1.5, layer == 0), vec2f(-0.85), vec2f(0.85));
  let n = normalize(n0 * sqrt(max(0.05, 1.0 - dot(o, o))) + across * k * o.x + along * k * o.y);
  // The pictures are sRGB, packed as they are.
  return Stuff(pow(c, vec3f(2.2)) * tint.rgb * 2.0, n, r.b, s.z);
}`;

/**
 * Whether a grain of snow is there: lumps end in crumbs, not in the edge of a polygon. inside: 0 at the rim of a lump, 1 well within it, as the builders painted it. Seen at a slant its outline crumbles too.
 * The noise is the height of loose snow itself, large and small: its lumps are round, so what breaks off is round, where a spiky noise would tear snow like paper.
 */
export const crumbles = shader<'uint'>(`
fn crumbles(p: vec3f, px: vec3f, py: vec3f, n: vec3f, v: vec3f, inside: vec3f, away: f32, loose: texture_2d<f32>, smp: sampler) -> u32 {
  // Laid on from whichever side the snow faces: on steep loads one picture from above would run down in streaks.
  let face = abs(n);
  let slant = 0.25 + abs(dot(n, v)) * 2.6; let far = smoothstep(7.0, 14.0, away);
  // Grains smaller than a sample are not there one by one.
  let lod = max(0.0, log2(max(length(px), length(py)) * 512.0 / 2.6) - 0.7);
  var there = 0u;
  for (var i = 0u; i < 4u; i++) {
    let o = SPOTS[i]; let at = p + px * o.x + py * o.y;
    // On a trunk it is a streak the wind has pressed into the furrows, not a blot.
    let q = select(select(at.zy, at.xy, face.z > face.x) * vec2f(1.5, 0.3), at.xz, face.y > max(face.x, face.z) * 0.45) / 2.6;
    let blot = (textureSampleLevel(loose, smp, q, lod).b - 0.5) * 2.4 + (textureSampleLevel(loose, smp, q.yx * 3.7 + 0.37, lod + 1.9).b - 0.5) * 1.1;
    let rough = clamp(0.42 + blot, 0.0, 1.0);
    // Too far to make out grains, the rim just draws back a little.
    if (mix(rough, 0.3, far) * 0.72 <= min((inside.x + inside.y * o.x + inside.z * o.y) * 1.15, slant)) { there |= 1u << i; }
  }
  return there;
}`, [covering as never]);

/** Which samples of a pixel a spray of needles covers. Its picture is read finer than for its colour: the mean of needles and gaps would be neither, and boughs would turn to paddles a few steps off. */
export const sprigs = shader<'uint'>(`
fn sprigs(at: vec2f, dx: vec2f, dy: vec2f, layer: i32, relief: texture_2d_array<f32>, smp: sampler) -> u32 {
  // Only at an edge do the four differ.
  let mid = textureSampleGrad(relief, smp, at, layer, dx * 0.5, dy * 0.5).b;
  if (mid > 0.97) { return 15u; } if (mid < 0.03) { return 0u; }
  var there = 0u;
  for (var i = 0u; i < 4u; i++) { let o = SPOTS[i]; if (textureSampleGrad(relief, smp, at + dx * o.x + dy * o.y, layer, dx * 0.3, dy * 0.3).b >= 0.5) { there |= 1u << i; } }
  return there;
}`, [covering as never]);

/** What a shader needs to draw the palette's materials: code to include, and its inputs. */
export function stuffOf(world: World): { code: unknown; inputs: Record<string, unknown> } {
  const colour = texture(world.stuff.colour), relief = texture(world.stuff.relief);
  return { code: wgsl(`const PALETTE = array<vec3f, ${world.head.palette.length}>(${world.head.palette.map((p) => `vec3f(${p.map(f).join(', ')})`).join(', ')});\n${stuffAt}`), inputs: { colour, relief, smp: sampler(colour) } };
}

/** How a programme's light moves: from shot to shot, like a fire, not at all, slowly from one map to the next, or as snow on an empty channel. */
type Programme = 'cuts' | 'fire' | 'still' | 'maps' | 'static';
const FLICK: Record<Programme, string> = { cuts: 'cuts', fire: 'blaze', still: '0.78', maps: '(0.7 + 0.12 * fract(sin(floor(t * 0.12) * 12.9898) * 43758.5453))', static: '(0.6 + 0.12 * fract(sin(floor(t * 24.0) * 12.9898) * 43758.5453))' };
/** What is on, house by house, where it is not something with cuts in it: the weather map, a channel that has gone off the air, a recorder that has stopped, a game somebody has paused. */
const ON: Record<string, Programme> = { show: 'maps', icicles: 'static', engineer: 'still', den: 'still' };

/** Everything whose light was worked out beforehand: houses, rooms, cars, snowmen, what stands in the yards. */
export class Solids {
  readonly scene = new Scene();
  private panes: { mesh: Mesh; spot: { value: Vector3 }; of: number }[] = [];
  private things: { mesh: Mesh; box: Box3; mid: Vector3; at: Vector3; turn: number; level: 'near' | 'far'; share: { value: number }; spot: { value: Vector3 }; only: boolean; swap: number }[] = [];
  private owned: { dispose(): void }[] = [];
  private box = new Box3();
  private shown = false;
  /** What the camcorder put on its tape last. The television of the house one can walk into is still plugged into it. */
  readonly live = texture(new DataTexture(new Uint8Array(4), 1, 1));
  readonly stuff: Record<string, unknown>;
  /** What the page knows of each material, and how it is laid on: code every solid's shader starts with. */
  readonly code: unknown;

  constructor(private view: View, private world: World, private light: Light, private power: Power, private state: unknown, private snow: { loose: unknown; land: unknown }, private film: unknown) {
    ({ code: this.code, inputs: this.stuff } = stuffOf(world));
    world.head.lots.forEach((l, i) => this.stand(world.houses[i], new Vector3(l.x, l.y, l.z), l.yaw, i + 1));
    for (const { model, lot } of world.insides) { const l = world.head.lots[lot]; this.stand(model, new Vector3(l.x, l.y, l.z), l.yaw, lot + 1, true); }
    for (const [i, yard] of world.yards) this.stand(yard, new Vector3(...yard.origin), 0, i < world.head.lots.length ? i + 1 : world.head.lots.length + 1);
  }

  private stand(m: Model, at: Vector3, yaw: number, circuit: number, live = false): void {
    const c = Math.cos(yaw), s = Math.sin(yaw), turned = (x: number, z: number) => [x * c + z * s, -x * s + z * c], levels = (['near', 'far'] as const).filter((l) => m.parts[l]);
    if (m.parts.pane) this.glaze(m, yaw, circuit);
    for (const level of levels) {
      const part = m.parts[level], g = shapeOf(m, level), box = new Box3();
      for (const x of [part.lo[0], part.hi[0]]) for (const z of [part.lo[2], part.hi[2]]) { const [a, b] = turned(x, z); box.expandByPoint(new Vector3(a, part.lo[1], b)); box.expandByPoint(new Vector3(a, part.hi[1], b)); }
      const share = uniform(1), spot = uniform(new Vector3()), mesh = new Mesh(g, this.paint(part, m.light[level], yaw, circuit, share, spot, level === 'near', live && level === 'near'));
      mesh.frustumCulled = false;
      mesh.renderOrder = level === 'near' ? 0 : 1;
      this.scene.add(mesh);
      this.things.push({ mesh, box, mid: box.getCenter(new Vector3()), at, turn: yaw, level, share, spot, only: levels.length === 1, swap: m.swap });
      this.owned.push(g, mesh.material as NodeMaterial);
    }
  }

  /** Glass: a faint picture of the night in it, and frost grown in from the corners where the house is old. */
  private glaze(m: Model, yaw: number, circuit: number): void {
    const part = m.parts.pane, g = shapeOf(m, 'pane'), n = new NodeMaterial(), v = this.view, spot = uniform(new Vector3()), lot = this.world.head.lots[circuit - 1] as { type: string } | undefined;
    const p = varyingProperty('vec3', 'vPaneP'), nrm = varyingProperty('vec3', 'vPaneN'), at = varyingProperty('vec4', 'vPaneAt'), size = varyingProperty('vec4', 'vPaneSize'), small = !m.light.near, old = small ? 0.45 : /cape|ranch/.test(lot?.type ?? '') ? 1 : 0.45, c = f(Math.cos(yaw)), s = f(Math.sin(yaw));
    const put = shader<'vec3'>(`
fn putPane(place: vec4u, spot: vec3f) -> vec3f {
  let q = vec3f(place.xyz) / 65535.0 * vec3f(${part.lo.map((x, i) => f(part.hi[i] - x)).join(', ')}) + vec3f(${part.lo.map(f).join(', ')});
  return vec3f(q.x * ${c} + q.z * ${s}, q.y, q.z * ${c} - q.x * ${s}) + spot;
}`);
    n.vertexNode = Fn(() => {
      const q = put({ place: attribute('place', 'uvec4'), spot }).toVar();
      p.assign(q); nrm.assign(shader<'vec3'>(`fn facePane(n: vec4f) -> vec3f { return vec3f(n.x * ${c} + n.z * ${s}, n.y, n.z * ${c} - n.x * ${s}); }`)({ n: attribute('normal', 'vec4') })); at.assign(attribute('coords', 'vec4')); size.assign(attribute('tint', 'vec4'));
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(q as never);
    })();
    n.fragmentNode = shader(`
fn drawPane(p: vec3f, n0: vec3f, at: vec4f, size: vec4f, eye: vec3f, night: vec3f, relief: texture_2d_array<f32>, colour: texture_2d_array<f32>, smp: sampler, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> vec4f {
  let away = distance(p, eye); let v = (p - eye) / away; let n = normalize(n0);
  let r = reflect(v, n); let k = 0.06 + 0.94 * pow(1.0 - clamp(abs(dot(v, n)), 0.0, 1.0), 5.0);
  let near_ = airAt(p + n * 0.5, sodium, air3, mains, smooth_);
  let mirror = k * (airAt(p + r * 7.0, sodium, air3, mains, smooth_) * ${small ? '0.015' : '0.16'} + heaven(r, night) * 1.6);
  // How far in from the sash, in metres; frost creeps in from the lower corners first. A car's panes are small, and it would close over them.
  let wide = size.xy * 4.0; let q = at.zw * wide; let e = min(min(q.x, wide.x - q.x), min(q.y, (wide.y - q.y) * 1.8));
  let low = 1.0 - at.w; let side = 1.0 - min(at.z, 1.0 - at.z) * 2.0;
  let much = ${f(old)} * (0.35 + 0.65 * fract(size.b * 7.31)) * (0.32 + 0.8 * low * low) * (0.4 + 0.75 * side * side);
  // The ice's own picture, whose cracks and clouds pass for ferns.
  const layer = 22;
  let fern = textureSampleLevel(colour, smp, q * 1.7 + size.b * 3.0, layer, 0.0).g * 0.6 + textureSampleLevel(colour, smp, q.yx * 4.6 + size.b * 7.0, layer, 0.0).g * 0.4;
  let frost = smoothstep(0.0, 0.55, much * 0.34 + ${small ? '0.0 - e * 2.6' : '0.05 - e'} + (fern - 0.3) * 0.3 * much) * smoothstep(0.02, 0.5, fern + 0.35 - e * 2.0);
  let cover = clamp(frost, 0.0, 0.86);
  // Lit from outside by what hangs round it, and from within.
  let white = (near_ * 0.12 + night * 0.25) * (0.7 + 0.6 * fern);
  let film = 0.05 * smoothstep(0.5, 0.0, at.w);
  return vec4f(mirror + white * cover, max(cover * 0.72, k * 0.5) + film);
}`, [airAt, heaven])({ p, n0: nrm, at, size, eye: cameraPosition, night: v.night, ...this.stuff, ...this.light.place }) as never;
    // The distance the solids keep in alpha stays what is behind the glass.
    n.transparent = true; n.depthWrite = false; n.side = DoubleSide; n.blending = CustomBlending; n.blendSrc = OneFactor; n.blendDst = OneMinusSrcAlphaFactor; n.blendSrcAlpha = ZeroFactor; n.blendDstAlpha = OneFactor;
    const mesh = new Mesh(g, n);
    mesh.frustumCulled = false; mesh.renderOrder = 8;
    this.scene.add(mesh);
    this.panes.push({ mesh, spot, of: this.things.length });
    this.owned.push(g, n);
  }

  private paint(part: Part, baked: { a: Texture; b: Texture; most: { a: number[]; b: number[] } } | undefined, yaw: number, circuit: number, share: unknown, spot: unknown, close: boolean, live = false): NodeMaterial {
    const v = this.view, m = new NodeMaterial(), glow = this.world.head.glow, picture = !!baked;
    const p = varyingProperty('vec4', 'vSolidP'), n = varyingProperty('vec3', 'vSolidN'), uv = varyingProperty('vec4', 'vSolidUv'), tint = varyingProperty('vec4', 'vSolidTint'), gl = varyingProperty('vec4', 'vSolidGlow'), gl2 = varyingProperty('vec4', 'vSolidGlow2');
    const span = (a: number[], b: number[]) => a.map((x, i) => f(b[i] - x)).join(', ');
    const put = shader(`
fn putSolid(place: vec4u, spot: vec3f) -> vec4f {
  let q = vec3f(place.xyz) / 65535.0 * vec3f(${span(part.lo, part.hi)}) + vec3f(${part.lo.map(f).join(', ')});
  return vec4f(vec3f(q.x * ${f(Math.cos(yaw))} + q.z * ${f(Math.sin(yaw))}, q.y, q.z * ${f(Math.cos(yaw))} - q.x * ${f(Math.sin(yaw))}) + spot, f32(place.w));
}`), face = shader<'vec3'>(`fn faceSolid(n: vec4f) -> vec3f { return vec3f(n.x * ${f(Math.cos(yaw))} + n.z * ${f(Math.sin(yaw))}, n.y, n.z * ${f(Math.cos(yaw))} - n.x * ${f(Math.sin(yaw))}); }`);
    m.vertexNode = Fn(() => {
      const q = put({ place: attribute('place', 'uvec4'), spot }).toVar() as unknown as { xyz: never };
      p.assign(q as never);
      n.assign(face({ n: attribute('normal', 'vec4') }));
      uv.assign(attribute('coords', 'vec4')); tint.assign(attribute('tint', 'vec4'));
      if (!picture) { gl.assign(part && this.has(part) ? attribute('glow', 'vec4') : (0 as never)); gl2.assign(this.has(part) ? attribute('glow2', 'vec4') : (0 as never)); }
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul((q as unknown as { xyz: never }).xyz as never);
    })();
    const [tl0, tl1, th0, th1] = part.tile, tile = [tl0, tl1, th0 - tl0, th1 - tl1].map(f);
    const tv = this.television(circuit), pics = baked ? { a: texture(baked.a), b: texture(baked.b) } : null, own = texture(this.power.circuits);
    m.fragmentNode = new Covered(shader(`
fn drawSolid(p: vec4f, n0: vec3f, uv: vec4f, tint: vec4f, gl: vec4f, gl2: vec4f, eye: vec3f, tele: f32, pixel: vec2f, share: f32, ${live ? 'live: texture_2d<f32>, film: f32, ' : ''}night: vec3f, t: f32, own: texture_2d<f32>, state: texture_2d<f32>, ${pics ? 'a: texture_2d<f32>, b: texture_2d<f32>, aS: sampler, ' : ''}colour: texture_2d_array<f32>, relief: texture_2d_array<f32>, smp: sampler, loose: texture_2d<f32>, land: texture_2d<f32>, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> vec4f {
  let away = distance(p.xyz, eye); let v = (p.xyz - eye) / away;
  cover = melts(pixel, share);
  let up = textureLoad(own, vec2i(${circuit}, 0), 0);
  // How everything changes from pixel to pixel has to be asked before anyone leaves; and most of a bough's pixels leave, for they fall between its needles.
  let tile = vec2f(${tile[0]}, ${tile[1]}) + uv.xy * vec2f(${tile[2]}, ${tile[3]}); let tx = dpdx(tile); let ty = dpdy(tile); let px = dpdx(p.xyz); let py = dpdy(p.xyz);
${pics ? '  let lx = dpdx(uv.zw); let ly = dpdy(uv.zw);\n' : ''}${close ? `  let rim = vec3f(tint.b, dpdx(tint.b), dpdy(tint.b)) * 2.0;
  if (PALETTE[i32(p.w + 0.5)].z > 4.5) { const over = vec2f(1.0, -1.0); cover &= sprigs(tile * over, tx * over, ty * over, i32(p.w + 0.5), relief, smp); }
  if (p.w < 0.5 && tint.b < 0.498) { cover &= crumbles(p.xyz, px, py, normalize(n0), v, rim, away / tele, loose, smp); }
` : ''}  if (cover == 0u) { discard; return vec4f(0.0); }
  // Wind has laid powder against the foot of everything, in no straight line.
  let foot = p.y - textureSampleLevel(land, smp, p.xz * vec2f(${f(1 / W)}, ${f(1 / D)}) + 0.5, 0.0).x;
  let powder = select(0.0, 1.0 - smoothstep(-0.05, 0.045, foot - 0.035 - 0.16 * (textureSampleLevel(loose, smp, vec2f(p.x + p.z, p.x - p.z) / 3.4, 3.0).b - 0.5)), foot > -0.3 && away < 40.0 * tele && p.w > 0.5 && PALETTE[i32(p.w + 0.5)].z < 0.5);
  // Snow keeps the distance from its rim in its tint's blue.
  let paint = select(tint, vec4f(tint.r, tint.g, tint.r, tint.a), p.w < 0.5);
  var s = stuffAt(p.w, tile, tx, ty, normalize(n0), px, py, paint, colour, relief, smp);
  if (powder > 0.0) { s.albedo = mix(s.albedo, vec3f(0.8), powder); s.n = normalize(mix(s.n, n0 + vec3f(0.0, 0.8, 0.0), powder)); s.rough = mix(s.rough, 1.0, powder); }
  var electric: vec3f; var sky: f32; var lamp: f32; var tv = 0.0;
${pics ? `
  let ea = clamp(textureSampleGrad(a, aS, uv.zw, lx, ly).rgb, vec3f(0.0), vec3f(1.0)); let eb = clamp(textureSampleGrad(b, aS, uv.zw, lx, ly).rgb, vec3f(0.0), vec3f(1.0));
  electric = ea * ea * vec3f(${baked!.most.a.map(f).join(', ')}); let rest = eb * eb * vec3f(${baked!.most.b.map(f).join(', ')});
  sky = rest.x; lamp = rest.y; tv = rest.z;` : `
  let g = clamp(gl, vec4f(0.0), vec4f(1.0)); let g2 = clamp(gl2.x, 0.0, 1.0);
  electric = g.rgb * g.rgb * ${f(glow)}; sky = g.a * g.a; lamp = g2 * g2 * ${f(glow)};`}
  let m = textureSampleLevel(mains, smooth_, p.xz * vec2f(${f(1 / W)}, ${f(1 / D)}) + 0.5, 0.0);
  // A string throws what it throws, but eyes even out what lies right behind it: walls and gutters must not outshine the glass.
  let strong = dot(electric, vec3f(0.3, 0.5, 0.2)); // Not so the white light of a porch lamp: a wall is hottest beside it, and falls off fast.
  let porch = smoothstep(0.3, 0.4, electric.g / max(electric.r, 1e-6)) * step(electric.g, electric.r) * step(electric.b, electric.g);
  electric *= 1.0 / (1.0 + mix(15.0, 2.5, porch) * max(strong - 0.005, 0.0) * smoothstep(0.03, 0.12, sky));
  // White under coloured lamps is still seen as white: snow gives up part of the colour that falls on it.
  if (p.w < 0.5) { electric = mix(electric, dot(electric, vec3f(0.45, 0.45, 0.1)) * vec3f(1.12, 0.9, 0.7), 0.5); }
  // A load of snow is thick: bright on its back, in its own shade below, and never quite smooth.
  var body = 1.0;
  if (p.w < 0.5) {
    body = mix(0.58, 1.1, smoothstep(-0.6, 0.6, mix(normalize(n0).y, s.n.y, 0.25)));
    if (away < 9.0 * tele) { let g = p.xz + p.yy * vec2f(0.8, 0.6); body *= mix(0.93 + 0.36 * (textureSampleLevel(colour, smp, g * 1.3, 16, 3.0).g * 0.55 + textureSampleLevel(colour, smp, g.yx * 5.0, 16, 2.5).g * 0.45), 1.0, smoothstep(5.0, 9.0, away / tele)); }
  }
  // Toward its rim it rounds over and thins, and the dark it lies on comes through.
  if (p.w < 0.5) { body *= mix(0.62, 1.0, smoothstep(0.02, 0.42, tint.b)); }
  // As in trees.ts: needles are the darkest green there is, not black; but only in the dark.
  let green = 1.0 + 1.3 * step(4.5, s.kind) + 1.1 * (step(abs(p.w - 16.0), 0.5) + step(4.5, s.kind) + step(abs(p.w - 14.0), 1.5)) * (1.0 - smoothstep(0.002, 0.012, strong));
  // Relief finer than the baked light: as if most of it came from out in front and above.
  let bend = clamp(0.72 + 0.55 * dot(s.n, normalize(n0 + vec3f(0.0, 0.35, 0.0))) - 0.27 * dot(n0, normalize(n0 + vec3f(0.0, 0.35, 0.0))), 0.35, 1.3);
  let round_ = ${picture ? '0.0' : '0.05'}; var about = vec3f(0.0);
  if (round_ > 0.0) { about = airAt(p.xyz + n0 * 0.7 + vec3f(0.0, 0.25, 0.0), sodium, air3, mains, smooth_) * round_; }
  // Snow lies everywhere and sends light back up and round into whatever is turned away from it.
  let fall = electric * up.rgb + sodium * (lamp * m.a) + about + night * (sky * ${picture ? '1.0' : '0.8'} + ${picture ? '0.22' : '0.34'} * clamp(0.75 - 0.45 * n0.y, 0.0, 1.0));
  // Televisions jump from shot to shot.
  let shot = floor(t * 0.31 + ${f((circuit * 0.37) % 1)}) * 1.618 + floor(t * 0.83) * 0.7071; let cuts = 0.45 + 0.55 * fract(sin(shot * 12.9898) * 43758.5453);
  // A yule log has no cuts: it wavers, and it is warm. A stopped recorder, a paused game and a set nobody has tuned do not move at all, or never stop.
  let blaze = 0.72 + 0.1 * sin(t * 5.3) + 0.09 * sin(t * 8.9 + 1.7) + 0.09 * sin(t * 2.1 + 0.6); let flick = ${FLICK[tv.on]};
  let screen = vec3f(${tv.light.map((x) => f(x)).join(', ')}) * flick * up.a;
  var sum = s.albedo * green * body * 0.3183 * (fall + screen * tv) * bend;
  if (s.kind > 1.5) {
    if (s.kind < 2.5) { let paint_ = max(mix(vec3f(dot(tint.rgb, vec3f(0.3, 0.6, 0.1))), tint.rgb, mix(0.94, 1.5, smoothstep(0.74, 0.92, 1.0 - tint.g / max(tint.r, 1e-3)))), vec3f(0.0));
      sum = paint_ * tint.a * 8.0 * up.rgb * 0.024 * keen(state) + sum * 0.2; }
    else if (s.kind < 3.5) {
${live ? `      if (all(tile >= vec2f(-0.001)) && all(tile <= vec2f(1.001))) {
        // The other end of the cable: whatever is being filmed, one field late, with nobody filming a blue screen.
        let on = pow(textureSampleLevel(live, smooth_, vec2f(tile.x, 1.0 - tile.y), 0.0).rgb, vec3f(2.2)) * vec3f(0.92, 1.0, 1.12); let curve = tile - 0.5;
        sum = up.a * mix(vec3f(0.004, 0.02, 0.2), on * (1.0 - 0.9 * dot(curve, curve)) + 0.004, step(0.5, film)) * 0.15;
      } else {` : '{'}
      // The picture is painted into the tint; reception is poor, a bar of brightness rolls through it, and now and then it is all snow.
      let speck = fract(sin(dot(floor(uv.xy * 5200.0), vec2f(12.9898, 78.233)) + floor(t * 24.0) * 1.7) * 43758.5453); let lost = ${tv.on === 'static' ? '1.0' : tv.on === 'cuts' ? `step(0.95, fract(sin(floor(t * 0.07 + ${f((circuit * 0.71) % 1)}) * 91.7) * 43758.5453))` : '0.0'};
      let roll = 0.86 + 0.14 * sin(uv.y * 160.0 - t * 2.1); let shown = tint.rgb * 1.3 * (0.8 + 0.4 * (speck - 0.5)) * roll;
      sum = up.a * mix(shown * (0.35 + 0.65 * flick), vec3f(0.62, 0.72, 0.85) * (0.25 + 0.75 * speck), lost) * max(tint.a, 0.15) * 0.16;
    } }
  }
  // What is smooth mirrors the bright air round it, and the sky.
  let shine = 1.0 - s.rough;
  if (shine > 0.45 && s.kind < 0.5${close ? '' : ' && away < 40.0 * tele'}) {
    let r = reflect(v, s.n); let k = 0.04 + 0.6 * pow(1.0 - clamp(dot(-v, s.n), 0.0, 1.0), 5.0);
    sum += k * smoothstep(0.45, 0.85, shine) * (airAt(p.xyz + r * 2.5, sodium, air3, mains, smooth_) * 0.2 + heaven(r, night) * step(0.0, r.y));
  }
  return vec4f(max(sum, vec3f(0.0)), exp(-${DISTANCE} * away));
}`, [covering as never, melts, crumbles, sprigs, keen, airAt, heaven, this.code as never])({ p, n0: n, uv, tint, gl, gl2, eye: cameraPosition, tele: v.tele, pixel: screenCoordinate.xy, share, ...(live ? { live: this.live, film: this.film } : {}), night: v.night, t: v.clock, own, state: this.state, ...this.snow, ...(pics ? { ...pics, aS: sampler(pics.a) } : {}), ...this.stuff, ...this.light.place })) as never;
    return m;
  }

  /** What the television of a house throws into its room, and how what is on it moves. */
  private television(circuit: number): { light: number[]; on: Programme } {
    const on = ON[this.world.head.lots[circuit - 1]?.name ?? ''] ?? 'cuts';
    const all = this.world.crate.get<Float32Array>('lamp');
    for (let i = 0; i < all.length; i += 9) if (all[i + 8] === 5 && Math.round(all[i + 6]) === circuit) {
      const [r, g, b] = [all[i + 3], all[i + 4], all[i + 5]], y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      return { light: [r, g, b].map((x) => (x / y) * 1.05), on: r > 1.4 * b ? 'fire' : on };
    }
    return { light: [0.8, 1.05, 1.5], on };
  }

  private has(part: Part): boolean { return [...this.world.yards.values()].some((y) => Object.values(y.parts).includes(part)); }

  /** Shows what is in the picture, each at its nearest copy, near or far version or both while they change places. */
  follow(eye: Vector3, sight: Frustum, tele: number): void {
    for (const o of this.things) {
      const x = eye.x + way(eye.x, o.at.x + o.mid.x, W) - o.mid.x, z = eye.z + way(eye.z, o.at.z + o.mid.z, D) - o.mid.z;
      this.box.copy(o.box).translate(o.spot.value.set(x, o.at.y, z));
      const d = this.box.distanceToPoint(eye), k = (o.swap + MELT / 2 - d / tele) / MELT, there = Math.min(1, (REACH - d) / FADE);
      // Out of the snow in the air, not out of nothing: at the end of what is drawn everything dissolves.
      o.share.value = Math.min(there, o.only ? 1 : o.level === 'near' ? Math.min(1, k) : k <= 0 ? 1 : k >= 1 ? 0 : -k);
      // Glass goes with the house it is in, as far as anyone could make it out.
      // The first time everything is drawn, so that no shader is left to be built during the walk.
      o.mesh.visible = !this.shown || ((o.level === 'near' || o.only ? k > 0 || o.only : k < 1) && d < REACH && sight.intersectsBox(this.box));
    }
    for (const g of this.panes) { const o = this.things[g.of]; g.spot.value.copy(o.spot.value); g.mesh.visible = o.mesh.visible; }
    this.shown = true;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
