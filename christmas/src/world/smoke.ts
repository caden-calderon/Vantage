import { CustomBlending, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, type Node, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor } from 'three/webgpu';
import { Fn as flow, attribute, cameraProjectionMatrix, cameraViewMatrix, positionGeometry, sampler, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { DISTANCE } from './haze';
import { NEAREST, REACH } from './layout';
import { type Light, airAt, heaven } from './light';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never, near = shader<'vec3'>(NEAREST);
/** Chimneys whose fire is still in, by house: across, up and back from the middle of its front, metres. The dark house has none. Lower ones are furnace pipes in the side wall, that puff and rest. */
const FLUES: Record<string, [number, number, number, number][]> = {
  show: [[-7.6, 7.7, -4.9, 1]], kids: [[-2.9, 6.8, -5, 1]], dinner: [[-5.8, 9.6, -4.3, 1]], couple: [[5.7, 5.9, -4.4, 1]], candles: [[-5.8, 9.5, -4, 1]], blue: [[0, 7.7, -3.6, 1]], engineer: [[8.9, 9.3, -4.3, 0.8]],
  grandmother: [[5.4, 7.9, -3.6, 1]], ladder: [[-9.2, 6.1, -3.6, 0.9]], party: [[7, 5.6, -4, 1], [10.3, 0.7, -5, 0.4]], den: [[10.2, 0.6, -5, 0.4]], icicles: [[-7.9, 0.7, -6, 0.4]],
};

/** Smoke that stands up out of a chimney in still air, leans, and comes apart in the snow; the breath of furnaces; and what steams: a manhole, a pot put out to cool, a cup. The size tells them apart: under 0.35 is steam, under 0.5 a furnace. */
export class Smoke {
  readonly mesh: Mesh;
  private owned: { dispose(): void }[];

  constructor(v: View & { clear: Node<'float'> }, world: World, light: Light, cloud: Node) {
    const spots: number[] = [], hut = world.head.things.find((t) => t.asset === 'hut');
    for (const l of world.head.lots) for (const [x, y, z, size] of FLUES[l.name] ?? []) { const c = Math.cos(l.yaw), s = Math.sin(l.yaw); spots.push(l.x + x * c + z * s, l.y + y, l.z - x * s + z * c, size); }
    if (hut) { const c = Math.cos(hut.yaw), s = Math.sin(hut.yaw), x = -0.95, z = -1.95; spots.push(hut.x + x * c + z * s, hut.y + 3.72, hut.z - x * s + z * c, 0.55); }
    for (const s of world.head.steam ?? []) spots.push(...s);
    const g = new InstancedBufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    g.setAttribute('spot', new InstancedBufferAttribute(new Float32Array(spots), 4));
    g.instanceCount = spots.length / 4;
    const at = varyingProperty('vec4', 'vSmokeAt'), p = varyingProperty('vec4', 'vSmokeP');
    const rise = shader<'mat4'>(`
fn rise(corner: vec3f, spot: vec4f, eye: vec3f, gale: vec3f) -> mat4x4f {
  let foot = nearest(spot.xyz, eye); let to = foot.xz - eye.xz; let d = length(to);
  let across = vec3f(-to.y, 0.0, to.x) / max(d, 0.1);
  let big = spot.w; let tall = select(select(9.0, 2.6, big < 0.5) * (0.6 + 0.4 * big), big * 4.5, big < 0.35);
  // It leans with the wind, more the higher it is; steam is gone before the wind has it, and a cup of 0.09 stands indoors.
  let h = corner.y; let lean = vec3f(gale.x, 0.0, gale.z) * h * h * tall * select(0.55, select(0.2, 0.0, abs(big - 0.09) < 0.005), big < 0.35);
  let q = foot + across * corner.x * (0.3 + 2.4 * h) * big + vec3f(0.0, h * tall, 0.0) + lean;
  return mat4x4f(vec4f(q, distance(q, eye)), vec4f(corner.x, h, spot.x * 0.37 + spot.z * 0.21, big), vec4f(select(0.0, 1.0, d < ${(REACH - 10).toFixed(1)}), 0.0, 0.0, 0.0), vec4f(0.0));
}`, [near]);
    const m = new NodeMaterial();
    m.vertexNode = Fn(() => {
      const q = rise({ corner: positionGeometry, spot: attribute('spot', 'vec4'), eye: v.eye, gale: v.gale }).toVar() as unknown as { element(i: number): { xyz: never } };
      p.assign(q.element(0) as never); at.assign(q.element(1) as never);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(q.element(0).xyz);
    })();
    m.fragmentNode = shader(`
fn drawSmoke(p: vec4f, at: vec4f, t: f32, clear: f32, air: vec3f, night: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  // Hidden by whatever stands before it, softly.
  let behind = -log(max(clear, 0.0001)) / ${DISTANCE}; let steam = at.w < 0.35;
  let shown = select(smoothstep(-0.2, 0.6, behind - p.w), smoothstep(-0.03, 0.12, behind - p.w), steam);
  if (shown <= 0.0) { return vec4f(0.0); }
  let h = at.y; let small = at.w < 0.5 && !steam; let pace = select(select(0.09, 0.3, small), 0.12 / (0.12 + at.w), steam);
  // It wanders from side to side as it goes up, and turns over on itself.
  let bend = (0.34 * sin(h * 7.0 - t * 0.5 + at.z * 5.0) + 0.2 * sin(h * 15.0 - t * 0.9 + at.z * 9.0)) * smoothstep(0.02, 0.5, h) * select(1.0, 0.45, steam); let x = at.x - bend;
  let q = vec3f(x * (0.12 + 0.3 * h), h * 0.8 - t * pace, at.z + t * 0.012);
  let a = textureSampleLevel(cloud, cloudS, q * vec3f(1.0, 0.8, 1.0), 0.0).x; let b = textureSampleLevel(cloud, cloudS, q * 2.3 + vec3f(a * 0.25, 0.0, 0.3), 0.0).x;
  let body = 1.0 - smoothstep(0.05, 0.62, abs(x + (a - 0.5) * 1.3 * h));
  let puff = select(1.0, smoothstep(0.35, 0.6, sin(t * 0.23 + at.z) * 0.5 + 0.5), small);
  let thick = body * smoothstep(0.2, 0.75, a * 0.6 + b * 0.5 + 0.35 * (1.0 - h)) * smoothstep(0.0, 0.05, h) * (1.0 - smoothstep(0.05, 0.6, h)) * puff;
  // Steam is whiter and thinner: wisps with clear air between them, gone at arm's length.
  let wisp = body * smoothstep(0.38, 0.72, a * 0.55 + b * 0.6) * smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.25, 0.95, h)) * 0.42;
  let cover = select(thick * 0.3 * smoothstep(0.35, 0.62, b + 0.25 * (1.0 - h)), wisp, steam) * shown;
  let lit = airAt(p.xyz, sodium, air3, mains, smooth_) * select(0.14, 0.3, steam) + heaven(vec3f(0.0, 0.4, 0.0), night) * 2.6;
  return vec4f(lit * exp(-air.x * p.w), 1.0) * cover;
}`, [airAt, heaven])({ p, at, t: v.clock, clear: v.clear, air: v.air, night: v.night, ...light.place, cloud, cloudS: sampler(cloud as never) }) as never;
    m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide; m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor;
    this.mesh = new Mesh(g, m);
    this.mesh.frustumCulled = false; this.mesh.renderOrder = -1;
    this.owned = [g, m];
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
