import { BufferGeometry, Float32BufferAttribute, Mesh, NodeMaterial, Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraProjectionMatrix, cameraViewMatrix, uniform, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { D, W, way } from './layout';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never;
/** Where it stands, seen from the bench behind the empty house: radians to the left of straight toward the street, so a little to the right, behind the twigs of the maple over there, and up from level. */
const TURN = -0.137, RISE = 0.232;
/** Metres: how far off it is drawn (behind everything there is, before the lens's end), and half its size there. */
const OFF = 236, WIDE = 0.72, TALL = 0.98;
/** Light of its middle, before the snow between. */
const LIT = 0.0095;
/** Metres round it in which the snowy air glows with it: two dots of tape hold no colour, and a lamp far off in snow has its yellow from this. */
const GLOW = 2.4;

/**
 * One lit window, high up beyond the trees: where she is now. It is no thing in the world but a way to look: it stands at the same place of the sky wherever one goes in that garden, so it never comes nearer, and there is no road to it.
 * Whatever stands there hides it, trunks, twigs, a roof; the snow falls before it. It hangs on none of the street's circuits: when they fail, it burns on.
 */
export class Hill {
  readonly mesh: Mesh;
  private shown = uniform(0);
  private toward = uniform(new Vector3(0, 0, 1));
  private from: { x: number; z: number; c: number; s: number } | null = null;
  private owned: { dispose(): void }[];

  constructor(view: View, world: World) {
    const lot = world.head.lots.find((l) => l.name === 'dark');
    if (lot) {
      const c = Math.cos(lot.yaw), s = Math.sin(lot.yaw), a = Math.sin(TURN), b = Math.cos(TURN);
      this.from = { x: lot.x, z: lot.z, c, s };
      this.toward.value.set((a * c + b * s) * Math.cos(RISE), Math.sin(RISE), (b * c - a * s) * Math.cos(RISE));
    }
    const g = new BufferGeometry(), n = new NodeMaterial(), q = varyingProperty('vec3', 'vHill');
    g.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
    // Never smaller than the tape can hold; what it grows by it loses in light. z: that share.
    const put = shader<'vec4'>(`
fn putHill(corner: vec3f, toward: vec3f, eye: vec3f, lens: vec2f, pixels: vec2f) -> vec4f {
  let across = normalize(vec3f(-toward.z, 0.0, toward.x)); let up = cross(across, toward);
  let least = ${OFF.toFixed(1)} * lens.y / max(pixels.y, 1.0) * 1.1;
  let half = max(vec2f(${WIDE}, ${TALL}), vec2f(least));
  let all = half + ${GLOW};
  return vec4f(eye + toward * ${OFF.toFixed(1)} + across * corner.x * all.x + up * corner.y * all.y, ${WIDE} * ${TALL} / (half.x * half.y));
}`);
    n.vertexNode = Fn(() => {
      const corner = attribute('position', 'vec3'), w = put({ corner, toward: this.toward, eye: view.eye, lens: view.lens, pixels: view.pixels }).toVar() as unknown as { xyz: never; w: never };
      q.assign(corner as never); (q as unknown as { z: { assign(x: never): void } }).z.assign(w.w);
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(w.xyz);
    })();
    // A lamp low in the room, a blind drawn a third of the way, one bar across and one up: more than a point only to somebody who looks through a lens. Alpha as the open sky has it.
    n.fragmentNode = shader(`
fn drawHill(at: vec3f, shown: f32, lens: vec2f, pixels: vec2f) -> vec4f {
  let pixel = ${OFF.toFixed(1)} * lens.y / max(pixels.y, 1.0); let soft = pixel / ${WIDE};
  let half = max(vec2f(${WIDE}, ${TALL}), vec2f(pixel * 1.1)); let from_ = at.xy * (half + ${GLOW}); let q = from_ / half;
  let beyond = max(abs(from_) - half, vec2f(0.0)); let far = length(beyond) / ${GLOW};
  let air = 0.17 * exp(-7.0 * far * far) * (1.0 - smoothstep(0.75, 1.0, far));
  let bar = max(1.0 - smoothstep(0.05, 0.05 + soft, abs(q.x)), 1.0 - smoothstep(0.035, 0.035 + soft, abs(q.y - 0.12))) / (1.0 + 2.0 * soft);
  let blind = mix(1.0, 0.55, smoothstep(0.36, 0.40, q.y));
  let lamp = 0.6 + 0.6 * exp(-2.2 * dot(q - vec2f(-0.3, -0.35), q - vec2f(-0.3, -0.35)));
  let glass = select(0.0, lamp * blind * (1.0 - 0.8 * bar), max(beyond.x, beyond.y) <= 0.0);
  return vec4f(${LIT} * shown * at.z * (vec3f(1.0, 0.46, 0.05) * glass + vec3f(1.0, 0.36, 0.02) * air), 0.0);
}`)({ at: q, shown: this.shown, lens: view.lens, pixels: view.pixels }) as never;
    this.mesh = new Mesh(g, n);
    this.mesh.frustumCulled = false;
    this.owned = [g, n];
  }

  /** Only out of doors in that garden, and only once one is well behind the house. */
  update(eye: Vector3, inside: boolean, dt: number): void {
    const f = this.from;
    let goal = 0;
    if (f && !inside) {
      const x = way(f.x, eye.x, W), z = way(f.z, eye.z, D), u = x * f.c - z * f.s, v = -(x * f.s + z * f.c), up = (a: number, b: number, t: number) => { const k = Math.min(1, Math.max(0, (t - a) / (b - a))); return k * k * (3 - 2 * k); };
      goal = up(12, 18, v) * (1 - up(34, 42, v)) * (1 - up(9, 13, Math.abs(u)));
    }
    this.shown.value = dt ? this.shown.value + (goal - this.shown.value) * (1 - Math.exp(-dt / 0.6)) : goal;
    this.mesh.visible = !dt || this.shown.value > 0.003;
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
