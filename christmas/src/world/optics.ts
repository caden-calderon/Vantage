import { FloatType, Matrix4, NearestFilter, NodeMaterial, QuadMesh, Quaternion, RenderTarget, RendererUtils, Vector3, type PerspectiveCamera, type Texture, type WebGPURenderer } from 'three/webgpu';
import { sampler, texture, uniform } from 'three/tsl';
import { Gait } from '../core/gait';
import type { Look } from '../core/gaze';
import { shader } from '../core/shader';
import { Breath } from './breath';

/** Whoever is looking: the scene shows their breath and the shade they cast. */
export interface Visitor { position: Vector3; body: Gait }

/** Brightness of the scene from the reference view, which exposure is set for. */
const LEVEL = 0.0011;
/** Seconds the phone's shutter stays open. */
const SHUTTER = 1 / 50;

/**
 * Exposure as a thing with a past. x: stops from the base in natural logs, y: how fast that is changing, z: what it is heading for.
 * Eyes narrow within a second or two and take many to open again. A phone waits until it is clearly wrong, then overshoots a little.
 */
const meter = shader(`
fn meter(halo: texture_2d<f32>, smp: sampler, past: texture_2d<f32>, dt: f32, look: f32) -> vec4f {
  var sum = 0.0; var total = 0.0;
  for (var y = 0; y < 6; y++) { for (var x = 0; x < 9; x++) {
    let uv = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(9.0, 6.0);
    let c = uv - vec2f(0.5, 0.55);
    let w = exp(-dot(c, c) * 3.0);
    sum += w * dot(textureSampleLevel(halo, smp, uv, 0.0).rgb, vec3f(0.2126, 0.7152, 0.0722)); total += w;
  } }
  let level = sum / total;
  let was = textureLoad(past, vec2i(0), 0);
  let off = -log(max(level, 1e-5) / ${LEVEL.toFixed(4)});
  let eyes = clamp(off * 0.42, -0.34, 0.3); let video = clamp(off * 0.6, -0.5, 0.34);
  // A cut: already used to it.
  if (dt <= 0.0) { let at = select(eyes, video, look > 0.5); return vec4f(at, 0.0, at, level); }
  if (look > 0.5) {
    let goal = select(was.z, video, abs(video - was.z) > 0.055);
    let speed = was.y + (12.0 * (goal - was.x) - 4.1 * was.y) * dt;
    return vec4f(was.x + speed * dt, speed, goal, level);
  }
  let rate = select(0.16, 0.95, eyes < was.x);
  return vec4f(was.x + (eyes - was.x) * (1.0 - exp(-dt * rate)), 0.0, eyes, level);
}`);

/** What the looking adds to the scene: which look, exposure over time, the shutter, the visitor's breath and shade. */
export class Optics {
  readonly look = uniform(0);
  /** From where the eye was when the shutter opened to where it is now, and which way it looked then. */
  readonly moved = uniform(new Vector3());
  readonly right = uniform(new Vector3(1, 0, 0));
  readonly up = uniform(new Vector3(0, 1, 0));
  readonly ahead = uniform(new Vector3(0, 0, -1));
  readonly feet = uniform(new Vector3(0, -99, 0));
  readonly breath = new Breath();
  /** Exposure, in one pixel. */
  readonly state;
  private targets = [0, 1].map(() => new RenderTarget(1, 1, { type: FloatType, depthBuffer: false, minFilter: NearestFilter, magFilter: NearestFilter }));
  private past = texture(this.targets[0].texture);
  private dt = uniform(0);
  private quad = new QuadMesh(new NodeMaterial());
  private turn = 0;
  private time = -1;
  private eye = new Vector3();
  private facing = new Quaternion();
  private then = new Quaternion();
  private frame = new Matrix4();

  constructor() { this.state = texture(this.targets[1].texture); }

  /** `halo` is the scene's own glow, blurred. */
  watch(halo: Texture): void {
    const source = texture(halo);
    (this.quad.material as NodeMaterial).fragmentNode = meter({ halo: source, smp: sampler(source), past: this.past, dt: this.dt, look: this.look }) as never;
  }

  set(look: Look): void { this.look.value = look === 'video' ? 1 : 0; this.time = -1; }

  update(time: number, fresh: boolean, camera: PerspectiveCamera, gale: Vector3, walk: Vector3, visitor?: Visitor): void {
    let dt = time - this.time;
    const { eye, facing, then, frame } = this, now = camera.position, cut = fresh || this.time < 0 || dt <= 0 || dt > 0.5;
    this.time = time;
    if (cut) { dt = 0; this.breath.clear(); eye.copy(now); facing.copy(camera.quaternion); }

    // One frame's movement, stretched or cut to the time the shutter is open.
    const open = dt > 0 ? SHUTTER / dt : 0;
    this.moved.value.subVectors(now, eye).multiplyScalar(open);
    then.copy(camera.quaternion).slerp(facing, open);
    frame.makeRotationFromQuaternion(then).extractBasis(this.right.value, this.up.value, this.ahead.value);
    this.ahead.value.negate();
    eye.copy(now); facing.copy(camera.quaternion);

    if (visitor) {
      this.feet.value.copy(visitor.position);
      const e = camera.matrixWorld.elements, up = this.scratch.set(e[4], e[5], e[6]), ahead = this.scratch2.set(-e[8], -e[9], -e[10]);
      if (dt > 0) this.breath.update(dt, now, ahead, up, walk, gale, visitor.body.breaths, Gait.INHALE, visitor.body.depth(), 1 / visitor.body.breathing, visitor.body.effort);
    }

    this.dt.value = dt;
  }

  /** The world was moved under the walker. */
  shift(x: number, z: number): void { this.eye.x += x; this.eye.z += z; this.breath.shift(x, z); }

  /** Reads the light of the frame just drawn, for the next one. Metering first would leave the GPU idle until the frame arrives. */
  expose(renderer: WebGPURenderer): void {
    const into = this.targets[this.turn], from = this.targets[1 - this.turn];
    this.past.value = from.texture;
    const state = RendererUtils.resetRendererState(renderer, {} as never);
    renderer.setRenderTarget(into);
    this.quad.render(renderer);
    RendererUtils.restoreRendererState(renderer, state);
    this.state.value = into.texture;
    this.turn = 1 - this.turn;
  }
  private scratch = new Vector3();
  private scratch2 = new Vector3();

  /** Stops from the base, their speed, their goal, and the brightness metered: for tests. */
  async read(renderer: WebGPURenderer): Promise<number[]> {
    return Array.from(await renderer.readRenderTargetPixelsAsync(this.targets[1 - this.turn], 0, 0, 1, 1) as unknown as Float32Array).slice(0, 4);
  }

  dispose(): void { for (const t of this.targets) t.dispose(); (this.quad.material as NodeMaterial).dispose(); }
}
