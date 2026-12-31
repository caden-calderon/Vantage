import { BufferGeometry, Float32BufferAttribute, Mesh, NodeMaterial, Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraProjectionMatrix, cameraViewMatrix, uniform, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import { seeded } from '../core/random';
import type { World } from './data';
import { DISTANCE } from './haze';
import { D, W, way } from './layout';
import type { Light } from './light';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never;
/** Metres: nearer than SHY it is gone; farther than FAR the lamp brings nothing back; it is never found nearer than MEETS, or it would stand there like a thing. */
const SHY = 11, FAR = 46, MEETS = 14;
/** Half the angle of the lamp's beam in which eyes throw it back, as a cosine; metres between a doe's eyes, and over the snow. */
const BEAM = 0.93, APART = 0.058, TALL = 1.12;
/** How far behind a front door the trees begin. */
const EDGE = 21;

/**
 * Somebody looks out from among the trees behind the gardens, and only the visitor's own lamp shows it: two eyes that throw the light back. A doe. She looks for as long as one stands still, and is gone
 * when one comes near; then there is only the wood. Nobody has to wait for her: she is wherever the beam first finds the edge of the trees.
 */
export class Eyes {
  readonly mesh: Mesh;
  private at = uniform(new Vector3());
  private open = uniform(0);
  private shine = 0;
  private spots: { x: number; y: number; z: number; shy: boolean }[] = [];
  private here = -1;
  private rand = seeded(41);
  private blink = 3;
  private owned: { dispose(): void }[];

  constructor(view: View, private light: Light, world: World, height: (x: number, z: number) => number) {
    // Between the trunks behind every house, a little to one side, where nothing stands before her as one comes round the house.
    const trees = world.crate.get<Float32Array>('trees'), spruce = world.head.kinds.map((k) => k.includes('spruce'));
    const clear = (x: number, z: number, ax: number, az: number) => {
      for (let i = 0; i < trees.length; i += 6) {
        const u = way(ax, trees[i + 1], W), v = way(az, trees[i + 3], D), dx = x - ax, dz = z - az, k = Math.min(1, Math.max(0, (u * dx + v * dz) / (dx * dx + dz * dz)));
        if (Math.hypot(u - dx * k, v - dz * k) < (spruce[trees[i]] ? 2.1 * trees[i + 5] : 0.45)) return false;
      }
      return true;
    };
    for (const l of world.head.lots) for (const side of [-1, 1]) for (let k = 0; k < 60; k++) {
      const c = Math.cos(l.yaw), s = Math.sin(l.yaw), at = (u: number, v: number): [number, number] => [l.x + u * c + v * s, l.z - u * s + v * c];
      const [x, z] = at(side * (2 + 11 * this.rand()), -(EDGE + 3 + 9 * this.rand())), [ax, az] = at(side * 2, -10);
      if (!clear(x, z, ax, az)) continue;
      this.spots.push({ x, y: height(x, z) + TALL, z, shy: false });
      break;
    }
    const g = new BufferGeometry(), corners: number[] = [], sides: number[] = [];
    for (const side of [-1, 1]) for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { corners.push(x, y, 0); sides.push(side); }
    g.setAttribute('position', new Float32BufferAttribute(corners, 3)); g.setAttribute('side', new Float32BufferAttribute(sides, 1));
    const n = new NodeMaterial(), q = varyingProperty('vec2', 'vEyeQ'), p = varyingProperty('vec3', 'vEyeP'), { torch, from_ } = light.place;
    const put = shader<'vec3'>(`
fn putEye(corner: vec3f, side: f32, at: vec3f, open: f32, eye: vec3f, right: vec3f, up: vec3f, lens: vec2f, pixels: vec2f) -> vec3f {
  let away = distance(at, eye);
  // Never smaller than the tape can hold.
  let size = max(0.0085, away * lens.y / max(pixels.y, 1.0) * 1.15);
  return at + right * (side * ${APART} + corner.x * size) + up * (corner.y * size * mix(0.12, 1.0, open));
}`);
    n.vertexNode = Fn(() => {
      const w = put({ corner: attribute('position', 'vec3'), side: attribute('side', 'float'), at: this.at, open: this.open, eye: view.eye, right: view.right, up: view.up, lens: view.lens, pixels: view.pixels }).toVar();
      p.assign(w as never); q.assign((attribute('position', 'vec3') as unknown as { xy: never }).xy);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(w as never);
    })();
    n.fragmentNode = shader(`
fn drawEye(p: vec3f, q: vec2f, open: f32, eye: vec3f, torch: vec4f, from_: vec3f) -> vec4f {
  if (dot(q, q) > 1.0) { discard; }
  let to = p - from_; let d2 = dot(to, to); let c = dot(to, torch.xyz) / sqrt(d2); let away = distance(p, eye);
  // The back of the eye sends light where it came from, some hundred times what white paper would.
  let back = 420.0 * torch.w * (0.85 * smoothstep(0.9, 0.985, c) + 0.15 * smoothstep(0.75, 0.94, c)) / (1.0 + d2);
  return vec4f(vec3f(0.78, 1.0, 0.62) * back * open * (1.0 - 0.45 * dot(q, q)), exp(-${DISTANCE} * away));
}`)({ p, q, open: this.open, eye: view.eye, torch, from_ }) as never;
    this.mesh = new Mesh(g, n);
    this.mesh.frustumCulled = false;
    this.owned = [g, n];
  }

  update(eye: Vector3, inside: boolean, dt: number): void {
    const { torch } = this.light, lit = torch.w > 0.005 && !inside, far = (s: { x: number; z: number }) => Math.hypot(way(eye.x, s.x, W), way(eye.z, s.z, D));
    const seen = (s: { x: number; y: number; z: number }) => { const x = way(eye.x, s.x, W), y = s.y - eye.y, z = way(eye.z, s.z, D); return (x * torch.x + y * torch.y + z * torch.z) / Math.hypot(x, y, z); };
    const now = this.spots[this.here];
    let goal = 0;
    if (now) {
      const d = far(now);
      // One has come too near, or walked round her: she turns her head away, and that was that.
      if (d < SHY) now.shy = true;
      if (now.shy || d > FAR + 8) { if (this.shine < 0.02) this.here = -1; } else goal = lit ? 1 : 0;
    } else if (lit) {
      let best = FAR;
      this.spots.forEach((s, i) => { const d = far(s); if (!s.shy && d > MEETS && d < best && seen(s) > BEAM) { best = d; this.here = i; } });
    }
    this.shine = dt ? this.shine + (goal - this.shine) * (1 - Math.exp(-dt / 0.05)) : goal;
    this.blink -= dt;
    if (this.blink < -0.16) this.blink = 2.5 + 5 * this.rand();
    this.open.value = this.shine * (this.blink < 0 ? Math.abs(this.blink + 0.08) / 0.08 : 1);
    const s = this.spots[this.here];
    this.mesh.visible = !dt || (!!s && this.shine > 0.01);
    if (s) this.at.value.set(eye.x + way(eye.x, s.x, W), s.y, eye.z + way(eye.z, s.z, D));
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
