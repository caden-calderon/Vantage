import { FloatType, Matrix4, NearestFilter, NodeMaterial, QuadMesh, Quaternion, RenderTarget, RendererUtils, Vector2, Vector3, type PerspectiveCamera, type Texture, type WebGPURenderer } from 'three/webgpu';
import { sampler, screenCoordinate, texture, uniform } from 'three/tsl';
import { Gait, wander } from '../core/gait';
import type { Look } from '../core/gaze';
import { shader } from '../core/shader';
import { Breath } from './breath';
import { share } from './camcorder';
import { Zoom } from './zoom';

/** Whoever is looking: the scene shows their breath and the shade they cast. */
export interface Visitor { position: Vector3; body: Gait }

/** Metered brightness that needs no correction: the street before the houses, by eyes and by camera. */
const LEVEL = 0.0016;
/** Seconds the camcorder's shutter stays open: all of its field. */
const SHUTTER = 1 / 60;
/** Seconds until eyes have closed most of the way to a brighter place, and opened to a darker one. */
const CLOSE = 2.2, OPEN = 9;
/** Seconds between the times a flake near the glass takes the autofocus with it, about, and how hard it is thrown, dioptres a second. */
const FLAKE = 26, THROW = 42;

/**
 * Seeing as a thing with a past, three pixels of it.
 * First exposure. x: stops from the base in natural logs, y: how fast that is changing (for eyes: a goal that itself trails), z: what it is heading for, w: the brightness metered.
 * Eyes narrow within a few seconds and take many to open again. The camera waits until it is clearly wrong, then overshoots a little.
 * Second the camera's white balance. xy: natural logs of what red and blue are multiplied by, zw: where they are heading.
 * Third its focus. x: dioptres it is set to, y: how fast that is changing, z: where it is heading, w: seconds it has been wrong.
 */
const meter = shader(`
fn meter(pixel: vec2f, halo: texture_2d<f32>, smp: sampler, solid: texture_2d<f32>, past: texture_2d<f32>, dt: f32, look: f32, wide: f32, lens: vec2f, kick: f32, home: f32, mood: vec2f) -> vec4f {
  let which = i32(pixel.x); let was = textureLoad(past, vec2i(which, 0), 0); let video = look > 0.5;
  let part = select(vec2f(1.0), share(lens, wide), video);

  if (which == 2) {
    // Whatever stands in the middle of the picture, nearest first.
    var sum = 0.0; var total = 0.0;
    for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
      let o = vec2f(f32(x), f32(y)); let w = exp(-0.25 * dot(o, o));
      let d = -log(max(textureSampleLevel(solid, smp, 0.5 + o * vec2f(0.05, 0.06) * part, 0.0).a, 0.0001)) * 50.0;
      sum += w / clamp(d, 0.35, 60.0); total += w;
    } }
    let near_ = sum / total;
    if (dt <= 0.0) { return vec4f(near_, 0.0, near_, 0.0); }
    // Contrast is all it goes by, so it takes a moment to notice, then swings past and back until it is sure.
    let wrong = select(0.0, was.w + dt, abs(near_ - was.z) > 0.06 + 0.12 * was.z);
    let goal = select(was.z, near_, wrong > 0.3);
    let speed = was.y + (52.0 * (goal - was.x) - 4.2 * was.y) * dt + kick;
    return vec4f(clamp(was.x + speed * dt, -0.6, 6.0), speed, goal, select(wrong, 0.0, wrong > 0.3));
  }

  var sum = vec3f(0.0); var logs = 0.0; var total = 0.0;
  for (var y = 0; y < 7; y++) { for (var x = 0; x < 11; x++) {
    let o = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(11.0, 7.0) - 0.5; let c = o - vec2f(0.0, 0.05);
    let w = exp(-dot(c, c) * 4.0); let s = textureSampleLevel(halo, smp, 0.5 + o * part, 0.0).rgb / 3.0;
    // The glow leaves out what is dim, by the cube; that is undone here, or a dark place would seem a pit.
    let l = max(dot(s, vec3f(0.2126, 0.7152, 0.0722)), 1e-9); let real = max(l, pow(l / 30000.0, 0.3333));
    sum += w * s * min(real / l, 40.0); logs += w * log(real); total += w;
  } }

  if (which == 1) {
    let c = max(sum / total, vec3f(1e-7));
    // Of a blue night it makes nothing: that is left blue. It only believes in lamps between a cloudy window and a bulb at home, and goes four fifths of the way.
    let found = vec2f(clamp(-0.8 * log(c.r / c.g), -0.38, 0.0), clamp(0.85 * log(c.g / c.b), 0.12, 0.82)) + mood;
    if (dt <= 0.0) { return vec4f(found, found); }
    let goal = select(was.zw, found, length(found - was.zw) > 0.09);
    return vec4f(was.xy + (goal - was.xy) * (1.0 - exp(-dt / 2.6)), goal);
  }

  // Eyes go by the whole view evenly, so one lamp going by does not close them; the camera takes a plain average, and lamps fool it.
  let level = select(exp(logs / total), 0.5 * exp(logs / total) + 0.5 * dot(sum / total, vec3f(0.2126, 0.7152, 0.0722)), video);
  let off = -log(max(level, 1e-6) / ${LEVEL});
  if (video) {
    // In the dark it turns its gain up as far as it goes, and shows more grain than picture: that is what one sees of a wood at night.
    // Indoors it may go further: there are walls near enough to come out of the grain, and somebody who wants to find the door.
    let found = clamp(off * 0.66, -1.25, 0.95 + 1.1 * home);
    if (dt <= 0.0) { return vec4f(found, 0.0, found, level); }
    let goal = select(was.z, found, abs(found - was.z) > 0.055);
    let speed = was.y + (12.0 * (goal - was.x) - 4.1 * was.y) * dt;
    return vec4f(clamp(was.x + speed * dt, -1.45, 1.35 + 1.1 * home), clamp(speed, -9.0, 9.0), goal, level);
  }
  let found = clamp(off * 0.42, -0.7, 0.55 + 1.1 * home);
  // A cut: already used to it.
  if (dt <= 0.0) { return vec4f(found, found, found, level); }
  // Twice slowed, so it neither starts nor stops with a jerk.
  let trail = was.y + (found - was.y) * (1.0 - exp(-dt / 0.9));
  return vec4f(clamp(was.x + (trail - was.x) * (1.0 - exp(-dt / select(${OPEN.toFixed(1)}, ${CLOSE.toFixed(1)}, trail < was.x))), -1.0, 0.7 + 1.1 * home), clamp(trail, -1.0, 0.7 + 1.1 * home), found, level);
}`, [share]);

/** What the looking adds to the scene: which look, exposure over time, the shutter, the visitor's breath and shade. */
export class Optics {
  readonly look = uniform(0);
  /** How far the camcorder's picture has opened from 4:3 to the whole page, 0 to 1. */
  readonly wide = uniform(0);
  /** Where that is heading. */
  full = false;
  /** From where the eye was when the shutter opened to where it is now, and which way it looked then. */
  readonly moved = uniform(new Vector3());
  readonly right = uniform(new Vector3(1, 0, 0));
  readonly up = uniform(new Vector3(0, 1, 0));
  readonly ahead = uniform(new Vector3(0, 0, -1));
  readonly feet = uniform(new Vector3(0, -99, 0));
  readonly breath = new Breath();
  readonly zoom = new Zoom();
  /** Seconds the camcorder has been running since it was last taken up. */
  readonly age = uniform(99);
  roll(): void { this.age.value = 0; }
  /** How hard the focus is searching, 0 to 1: for the ear. */
  searching = 0;
  /** Exposure, white balance and focus, in three pixels. */
  readonly state;
  /** This frame has nothing to do with the last. */
  cut = true;
  private targets = [0, 1].map(() => new RenderTarget(3, 1, { type: FloatType, depthBuffer: false, minFilter: NearestFilter, magFilter: NearestFilter }));
  private past = texture(this.targets[0].texture);
  private dt = uniform(0);
  private kick = uniform(0);
  /** 1 in a house, 0 out of doors. */
  private home = uniform(0);
  private mood = uniform(new Vector2());
  private quad = new QuadMesh(new NodeMaterial());
  private turn = 0;
  private ran = false;
  private time = -1;
  private eye = new Vector3();
  private facing = new Quaternion();
  private then = new Quaternion();
  private frame = new Matrix4();

  constructor() { this.state = texture(this.targets[1].texture); }

  /** `halo` is the scene's own glow, blurred; `solid` keeps distance in its alpha. */
  watch(halo: Texture, solid: Texture, lens: unknown): void {
    const source = texture(halo);
    (this.quad.material as NodeMaterial).fragmentNode = meter({ pixel: screenCoordinate.xy, halo: source, smp: sampler(source), solid: texture(solid), past: this.past, dt: this.dt, look: this.look, wide: this.wide, lens, kick: this.kick, home: this.home, mood: this.mood }) as never;
  }

  set(look: Look): void { this.look.value = look === 'video' ? 1 : 0; this.time = -1; }

  /** `cold`: 1 where breath shows, 0 in a heated house. */
  update(time: number, fresh: boolean, camera: PerspectiveCamera, gale: Vector3, walk: Vector3, visitor?: Visitor, cold = 1): void {
    let dt = time - this.time;
    const { eye, facing, then, frame } = this, now = camera.position, cut = fresh || this.time < 0 || dt <= 0 || dt > 0.5;
    this.time = time; this.cut = cut;
    const open_ = this.full ? 1 : 0, left = open_ - this.wide.value;
    this.wide.value = cut || Math.abs(left) < 0.002 ? open_ : this.wide.value + left * (1 - Math.exp(-dt * 9));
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
      if (dt > 0) this.breath.update(dt, now, ahead, up, walk, gale, visitor.body.breaths, Gait.INHALE, visitor.body.depth() * cold, 1 / visitor.body.breathing, visitor.body.effort, visitor.body.breath.now.noseout);
    }

    this.dt.value = dt;
    if (dt > 0) this.age.value = Math.min(99, this.age.value + dt);
    // The camera's own moods: its white wanders, and at uneven times a flake close to the glass is what it takes for the subject.
    this.mood.value.set(0.07 * wander(time * 0.05, 61), 0.13 * wander(time * 0.06, 62));
    const turn = Math.floor(time / FLAKE), when = turn * FLAKE + (0.5 + 0.4 * wander(turn * 0.77 + 0.4, 63)) * FLAKE;
    // The focus loses its hold for a moment each time the zoom starts or stops.
    const runs = this.zoom.speed !== 0; let kick = dt > 0 && time >= when && time - dt < when ? THROW : 0;
    if (dt > 0 && runs !== this.ran && this.zoom.at > 0.15) kick += (runs ? 0.25 : 0.4) * THROW * (0.4 + this.zoom.at) * (wander(time, 64) > 0 ? 1 : -1);
    this.ran = runs; this.kick.value = kick; this.home.value = 1 - cold;
    this.searching = kick ? 1 : Math.max(0, this.searching - dt * 1.7);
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
