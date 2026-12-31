import { Box3, type BufferGeometry, DoubleSide, type Frustum, InstancedBufferAttribute, type InstancedBufferGeometry, Mesh, NodeMaterial, Scene, type Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, frontFacing, sampler, screenCoordinate, texture, varyingProperty, wgsl } from 'three/tsl';
import { shader } from '../core/shader';
import type { Part, World } from './data';
import { Covered, covering, melts } from './cover';
import { DISTANCE } from './haze';
import { D, REACH, W, way } from './layout';
import { type Light, airAt, torchAt, heaven } from './light';
import { FADE, crumbles, shapeOf, sprigs } from './solids';
import type { View } from './view';

/** The palette's number for what is cut out of a picture; the first such material is the spray boughs are built with, the last what they wear in the woods. */
const LEAF = 5;
const Fn = flow as unknown as (f: () => unknown) => () => never;
const f = (n: number) => n.toFixed(6);
const LEVELS = ['near', 'far', 'speck'] as const;
/** Where each version gives way to the next, and over how many metres. */
const SWAPS = [22, 60], MELTS = [4, 12];

interface Kind { levels: { mesh: Mesh; spot: InstancedBufferAttribute; turn: InstancedBufferAttribute; many: number }[]; spots: { x: number; y: number; z: number; yaw: number; scale: number }[]; box: Box3 }

/** Trees, each kind drawn many times over. Their light is not baked: it is whatever passes through the air where they stand. */
export class Trees {
  readonly scene = new Scene();
  private kinds: Kind[] = [];
  private owned: { dispose(): void }[] = [];
  private box = new Box3();
  private shown = false;
  private order: { k: number; i: number; d: number }[] = [];

  constructor(private view: View, private world: World, private light: Light, private snow: { loose: unknown; land: unknown }) {
    const list = world.crate.get('trees'), n = list.length / 6;
    world.trees.forEach((m, k) => {
      const spots = [], one = m.parts.near;
      for (let i = 0; i < n; i++) if (list[i * 6] === k) spots.push({ x: list[i * 6 + 1], y: list[i * 6 + 2], z: list[i * 6 + 3], yaw: list[i * 6 + 4], scale: list[i * 6 + 5] });
      const reach = Math.max(...[one.lo[0], one.hi[0], one.lo[2], one.hi[2]].map(Math.abs));
      const levels = LEVELS.filter((l) => m.parts[l]).map((level, i) => {
        const g = shapeOf(m, level, true) as InstancedBufferGeometry, spot = new InstancedBufferAttribute(new Float32Array(Math.max(1, spots.length) * 4), 4), turn = new InstancedBufferAttribute(new Float32Array(Math.max(1, spots.length) * 4), 4);
        g.setAttribute('spot', spot); g.setAttribute('turn', turn);
        const mesh = new Mesh(g as BufferGeometry, this.paint(m.parts[level], i));
        mesh.frustumCulled = false; mesh.renderOrder = 1 + i * 0.1;
        this.scene.add(mesh);
        this.owned.push(g, mesh.material as NodeMaterial);
        return { mesh, spot, turn, many: 0 };
      });
      this.kinds.push({ levels, spots, box: new Box3() });
      this.kinds[k].box.min.set(-reach, one.lo[1], -reach); this.kinds[k].box.max.set(reach, one.hi[1], reach);
    });
  }

  private paint(part: Part, level: number): NodeMaterial {
    const v = this.view, m = new NodeMaterial(), p = varyingProperty('vec4', 'vTreeP'), n = varyingProperty('vec4', 'vTreeN'), uv = varyingProperty('vec2', 'vTreeUv'), tint = varyingProperty('vec4', 'vTreeTint'), lit = varyingProperty('vec3', 'vTreeLit');
    const colour = texture(this.world.stuff.colour), span = part.lo.map((x, i) => f(part.hi[i] - x)).join(', ');
    const grow = shader<'mat4'>(`
fn grow(place: vec4u, normal: vec4f, coords: vec4f, spot: vec4f, turn: vec4f, eye: vec3f, t: f32, gale: vec3f, night: vec3f, torch: vec4f, from_: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> mat4x4f {
  var q = (vec3f(place.xyz) / 65535.0 * vec3f(${span}) + vec3f(${part.lo.map(f).join(', ')})) * spot.w;
  // Barely a breath: the tops lean, twigs and boughs stir each in its own time.
  let high = q.y * 0.1; let out = length(q.xz);
  let a = turn.w * 6.28;
  let sway = vec3f(sin(t * 0.7 + a), 0.0, cos(t * 0.57 + a * 1.7)) * high * high * 0.012 + vec3f(sin(t * 1.9 + q.y * 1.3 + a), 0.6 * sin(t * 1.5 + q.x + q.z + a), cos(t * 1.7 + q.x * 1.1)) * 0.006 * min(out, 3.0);
  q += sway * (0.6 + 0.5 * length(gale.xz));
  let w = vec3f(q.x * turn.x + q.z * turn.y, q.y, q.z * turn.x - q.x * turn.y) + spot.xyz;
  let n = vec3f(normal.x * turn.x + normal.z * turn.y, normal.y, normal.z * turn.x - normal.x * turn.y);
  // The air a little way off along the face: that is the side it is lit from.
  let l = airAt(w + n * 0.9, sodium, air3, mains, smooth_) + 2.0 * torchAt(w, n * 0.7, torch, from_);
  return mat4x4f(vec4f(w, f32(place.w)), vec4f(n, turn.z), vec4f(l, 0.0), vec4f(vec2f(${f(part.tile[0])}, ${f(part.tile[1])}) + coords.xy * vec2f(${f(part.tile[2] - part.tile[0])}, ${f(part.tile[3] - part.tile[1])}), 0.0, 0.0));
}`, [airAt, torchAt]);
    m.vertexNode = Fn(() => {
      const g = grow({ place: attribute('place', 'uvec4'), normal: attribute('normal', 'vec4'), coords: attribute('coords', 'vec4'), spot: attribute('spot', 'vec4'), turn: attribute('turn', 'vec4'), eye: cameraPosition, t: v.clock, gale: v.gale, night: v.night, ...this.light.place }).toVar() as unknown as { element(i: number): { xyz: never; xy: never } };
      p.assign(g.element(0) as never); n.assign(g.element(1) as never); lit.assign(g.element(2).xyz); uv.assign(g.element(3).xy); tint.assign(attribute('tint', 'vec4'));
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(g.element(0).xyz);
    })();
    const metres = this.world.head.palette.map((q) => f(q[0])), needles = 16, kinds = this.world.head.palette.map((q) => q[2]), spray = kinds.indexOf(LEAF), wild = kinds.lastIndexOf(LEAF);
    const cut = `  let atx = dpdx(at); let aty = dpdy(at); let px = dpdx(p.xyz); let py = dpdy(p.xyz); let rim = vec3f(tint.b, dpdx(tint.b), dpdy(tint.b)) * 2.0;
  if (abs(p.w - ${spray}.0) < 0.5) { cover &= sprigs(at, atx, aty, layer, relief, smp); }
  // On the side of a trunk only grains hold, in the furrows: nothing there is well within a lump.
  let upright = 1.0 - smoothstep(0.25, 0.6, abs(normalize(n0.xyz).y));
  if (p.w < 0.5 && (tint.b < 0.498 || upright > 0.0)) { cover &= crumbles(p.xyz, px, py, normalize(n0.xyz), normalize(p.xyz - eye), rim * vec3f(1.0 - 0.62 * upright), away / tele, loose, smp); }
`;
    m.fragmentNode = new Covered(shader(`
fn drawTree(p: vec4f, face: f32, n0: vec4f, uv: vec2f, tint: vec4f, lit: vec3f, eye: vec3f, tele: f32, pixel: vec2f, night: vec3f, colour: texture_2d_array<f32>, relief: texture_2d_array<f32>, smp: sampler, loose: texture_2d<f32>, land: texture_2d<f32>) -> vec4f {
  let away = distance(p.xyz, eye);
  cover = melts(pixel, n0.w);
  let layer = select(i32(p.w + 0.5), ${wild}, abs(p.w - ${spray}.0) < 0.5); let at = uv * vec2f(1.0, -1.0) / METRES[layer];
${level === 0 ? cut : ''}  if (cover == 0u) { discard; }
  // Needles would be black at night to a camera; to eyes they are the darkest green there is.
  let green = step(abs(p.w - 14.0), 1.5) + step(abs(p.w - ${needles}.0), 0.5) + step(abs(p.w - ${spray}.0), 0.5);
  let paint = select(tint.rgb, tint.rgr, p.w < 0.5);
  var c = (1.0 + 2.1 * green) * ${level < 2 ? 'pow(textureSample(colour, smp, at, layer).rgb, vec3f(2.2))' : 'pow(textureSampleLevel(colour, smp, at, layer, 5.0).rgb, vec3f(2.2))'} * paint * 2.0;
  let snow = step(p.w, 0.5);${level === 0 ? ' c *= mix(1.0, mix(0.62, 1.0, smoothstep(0.02, 0.42, tint.b)), snow);' : ''}
${level === 0 ? `  // Powder has blown up against the foot of the trunk and lies in the cracks of its bark, in no straight line.
  if (p.w > 0.5 && away < 40.0 * tele) {
    let foot = p.y - textureSampleLevel(land, smp, p.xz * vec2f(${f(1 / W)}, ${f(1 / D)}) + 0.5, 0.0).x;
    let heap = textureSampleLevel(loose, smp, vec2f(p.x + p.z, p.x - p.z) / 2.6, 3.0).b - 0.5;
    if (foot < 0.4) { c = mix(c, vec3f(0.8), 1.0 - smoothstep(-0.03, 0.05, foot - 0.015 - 0.2 * heap - 0.1 * (textureSampleLevel(loose, smp, vec2f(p.x - p.z, p.y * 2.0) / 0.7, 2.0).b - 0.5))); }
  }
` : ''}  // Twigs and sprigs are thin and seen from both sides; needles carry normals of their own, that are right either way.
  let n = normalize(n0.xyz) * mix(1.0, face, snow);
  // Alpha of a tree's tint is how open a spot is to the outside.
  let open = tint.a;
  // From above, and back up off the snow that lies everywhere.
  let sky = night * (0.25 + 0.65 * clamp(n.y * 0.6 + 0.4, 0.0, 1.0) + 0.5 * clamp(0.6 - 0.4 * n.y, 0.0, 1.0)) * (0.35 + 0.65 * open);
  // Of the light that passes a spot from all round, a face gets about a third.
  let near_ = lit * mix(0.5, 0.4, snow) * (0.35 + 0.65 * open);
  return vec4f(c * 0.3183 * (sky + near_), exp(-${DISTANCE} * away));
}`, [covering as never, melts, crumbles, sprigs, heaven, wgsl(`const METRES = array<f32, ${metres.length}>(${metres.join(', ')});`) as never])({ p, face: frontFacing.select(1, -1), n0: n, uv, tint, lit, eye: cameraPosition, tele: v.tele, pixel: screenCoordinate.xy, night: v.night, colour, relief: texture(this.world.stuff.relief), smp: sampler(colour), ...this.snow })) as never;
    m.side = DoubleSide;
    return m;
  }

  /** Lays out what is in the picture, nearest first. */
  follow(eye: Vector3, sight: Frustum, tele: number): void {
    this.order.length = 0;
    for (const k of this.kinds) for (const l of k.levels) l.many = 0;
    this.kinds.forEach((k, ki) => k.spots.forEach((s, i) => {
      const x = eye.x + way(eye.x, s.x, W), z = eye.z + way(eye.z, s.z, D), d = Math.hypot(x - eye.x, z - eye.z);
      if (d > REACH) return;
      this.box.copy(k.box);
      this.box.min.multiplyScalar(s.scale); this.box.max.multiplyScalar(s.scale);
      this.box.min.x += x; this.box.max.x += x; this.box.min.y += s.y; this.box.max.y += s.y; this.box.min.z += z; this.box.max.z += z;
      if (sight.intersectsBox(this.box)) this.order.push({ k: ki, i, d });
    }));
    this.order.sort((a, b) => a.d - b.d);
    for (const { k: ki, i, d } of this.order) {
      const k = this.kinds[ki], s = k.spots[i], x = eye.x + way(eye.x, s.x, W), z = eye.z + way(eye.z, s.z, D), last = k.levels.length - 1;
      const put = (level: number, share: number) => {
        const l = k.levels[level], n = l.many++ * 4, a = l.spot.array as Float32Array, b = l.turn.array as Float32Array;
        a[n] = x; a[n + 1] = s.y; a[n + 2] = z; a[n + 3] = s.scale;
        b[n] = Math.cos(s.yaw); b[n + 1] = Math.sin(s.yaw); b[n + 2] = share; b[n + 3] = (i * 0.618) % 1;
      };
      // By how large it looks, not by how far it is: a lens brings the good ones back. And at the end of what is drawn a tree dissolves into the snow.
      const looks = d / tele / Math.min(1, s.scale), there = Math.min(1, (REACH - d) / FADE);
      let level = 0;
      while (level < last && looks > SWAPS[level] + MELTS[level] / 2) level++;
      // Coming to the end of this one, the next is already there.
      const share = level < last ? (SWAPS[level] + MELTS[level] / 2 - looks) / MELTS[level] : 1;
      put(level, Math.min(1, share, Math.max(0.001, there)));
      if (share < 1) put(level + 1, -Math.max(0.001, share));
    }
    for (const k of this.kinds) for (const { mesh, spot, turn, many } of k.levels) {
      mesh.visible = many > 0 || !this.shown;
      (mesh.geometry as InstancedBufferGeometry).instanceCount = this.shown ? many : Math.max(1, many);
      if (many) for (const a of [spot, turn]) { a.clearUpdateRanges(); a.addUpdateRange(0, many * 4); a.needsUpdate = true; }
    }
    this.shown = true;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
