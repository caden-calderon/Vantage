import { Vector3, type PerspectiveCamera } from 'three/webgpu';
import { BRISK, Gait, WALK } from './gait';
import { Gaze, type Look } from './gaze';

export interface Ground {
  /** Height of the walking surface. */
  height(x: number, z: number): number;
  /** Clamp a position to where a body can stand, in place. */
  confine(p: Vector3): void;
  /** On ground without end, bring a far-off position back to an identical nearer one. */
  wrap?(p: Vector3): void;
  /** Metres from standing eyes to what they rest on, looking this way. */
  sight?(p: Vector3, yaw: number, pitch: number): number;
}
export interface Step { x: number; z: number; heading: number; left: boolean; bare?: boolean }
/** What the visitor wants: ahead and to the right, each -1 to 1, and whether in a hurry. */
export interface Intent { ahead: number; right: number; brisk: boolean }

const EYE = 1.62;
/** Metres a second squared: how hard legs push off, and how soon they can stop a body. */
const PUSH = 3.2, BRAKE = 2.6;

const AHEAD: Intent = { ahead: 1, right: 0, brisk: false };

/** Free first-person walking: pointer lock, a body with weight, a gait that lands real steps. */
export class Walker {
  readonly position = new Vector3();
  /** Over the ground, without the head's own motion. */
  readonly velocity = new Vector3();
  readonly body = new Gait();
  yaw = 0;
  pitch = 0;
  look: Look = 'eyes';
  /** How many times nearer the lens brings things: the hand slows down with it. */
  times = 1;
  /** How much of the body's motion reaches the view: less for those who asked their system for less. */
  motion = 1;
  onStep: ((s: Step) => void) | null = null;
  private keys = new Set<string>();
  private stop = new AbortController();
  private gaze = new Gaze();
  /** Which way the feet point. */
  private facing = 0;
  private pivoting = false;
  private lastYaw = 0;
  private lastPitch = 0;
  private foot = new Vector3();

  constructor(private camera: PerspectiveCamera, private ground: Ground, element: HTMLElement) {
    camera.rotation.order = 'YXZ';
    const { signal } = this.stop;
    const calm = matchMedia('(prefers-reduced-motion: reduce)');
    const heed = () => { this.motion = calm.matches ? 0.25 : 1; };
    heed();
    calm.addEventListener('change', heed, { signal });
    element.addEventListener('click', () => { void element.requestPointerLock(); }, { signal });
    document.addEventListener('mousemove', (e) => {
      if (document.pointerLockElement !== element) return;
      const turn = 0.0019 / this.times ** 0.9;
      this.yaw -= e.movementX * turn;
      this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch - e.movementY * turn));
    }, { signal });
    document.addEventListener('keydown', (e) => this.keys.add(e.code), { signal });
    document.addEventListener('keyup', (e) => this.keys.delete(e.code), { signal });
    window.addEventListener('blur', () => this.keys.clear(), { signal });
  }

  place(x: number, z: number, yaw: number, pitch: number): void {
    this.position.set(x, 0, z);
    this.yaw = this.facing = this.lastYaw = yaw;
    this.pitch = this.lastPitch = pitch;
    this.pivoting = false;
    this.velocity.set(0, 0, 0);
    this.body.rest();
    this.gaze.reset();
    this.see(0, 0, 0);
  }

  private wish(): Intent {
    const on = (...c: string[]) => (c.some((k) => this.keys.has(k)) ? 1 : 0);
    return { ahead: on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown'), right: on('KeyD', 'ArrowRight') - on('KeyA', 'ArrowLeft'), brisk: on('ShiftLeft', 'ShiftRight') > 0 };
  }

  /** `drive` walks without input, for timing and motion tests: straight ahead, or as told. */
  update(dt: number, drive: boolean | Intent = false): void {
    if (dt <= 0) return;
    const want = drive === true ? AHEAD : drive || this.wish(), p = this.position, vel = this.velocity;
    let { ahead: f, right: r } = want;
    const len = Math.hypot(f, r), going = len > 0;
    if (len > 1) { f /= len; r /= len; }
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw);
    const dx = -s * f + c * r, dz = -c * f - s * r;

    // People slow down uphill, and are never as quick sideways or backwards.
    const slope = (x: number, z: number) => this.ground.height(p.x + x * 0.4, p.z + z * 0.4) - this.ground.height(p.x - x * 0.4, p.z - z * 0.4);
    const climb = going ? slope(dx, dz) / 0.8 : 0;
    const speed = (want.brisk ? BRISK : WALK) * Math.max(0.35, 1 - 1.3 * Math.max(0, climb)) * (1 - 0.3 * Math.max(0, -f) - 0.15 * Math.abs(r));
    const ex = dx * speed - vel.x, ez = dz * speed - vel.z, gap = Math.hypot(ex, ez);
    const was = Math.hypot(vel.x, vel.z);
    if (gap > 1e-4) {
      const most = (going ? PUSH : BRAKE) * (want.brisk ? 1.25 : 1) * dt, change = Math.min(gap * (1 - Math.exp(-dt * 6.5)), most) / gap;
      vel.x += ex * change; vel.z += ez * change;
      if (!going && Math.hypot(vel.x, vel.z) < 0.03) vel.set(0, 0, 0);
    }
    // Nobody walks flat into a railing: slow down over the last stretch, then the legs stop as well.
    const free = Math.hypot(vel.x, vel.z);
    vel.x = this.near(vel.x, 1, 0); vel.z = this.near(vel.z, 0, 1);
    const tx = p.x + vel.x * dt, tz = p.z + vel.z * dt;
    p.x = tx; p.z = tz;
    this.ground.confine(p);
    if (Math.abs(p.x - tx) > 1e-6) vel.x = 0;
    if (Math.abs(p.z - tz) > 1e-6) vel.z = 0;
    const now = Math.hypot(vel.x, vel.z), blocked = now < 0.1 && free - now > 1e-3;

    // Looking far round while standing brings the feet along.
    if (now > 0.3) { this.facing += this.away() * (1 - Math.exp(-dt * 6)); this.pivoting = false; }
    else if (Math.abs(this.away()) > 0.95) this.pivoting = true;
    if (this.pivoting) {
      const left = this.away();
      this.facing += Math.sign(left) * Math.min(Math.abs(left), 1.9 * dt);
      if (Math.abs(left) < 0.05) this.pivoting = false;
    }

    const turning = (this.yaw - this.lastYaw) / dt, tilting = (this.pitch - this.lastPitch) / dt;
    this.lastYaw = this.yaw; this.lastPitch = this.pitch;
    const along = now > 0.05 ? slope(vel.x / now, vel.z / now) / 0.8 : 0;
    const landed = this.body.update(dt, { speed: now, push: Math.max(-4, Math.min(4, (now - was) / dt)), slope: along, turning, going: going && !blocked, pivoting: this.pivoting });
    if (landed) this.land(now);
    this.ground.wrap?.(p);
    this.see(dt, turning, tilting);
  }

  /** A speed along one axis, held to what still lets legs stop in the room left. */
  private near(speed: number, x: number, z: number): number {
    const way = Math.sign(speed), p = this.position, t = this.foot.set(p.x + x * way * 0.7, 0, p.z + z * way * 0.7);
    this.ground.confine(t);
    const room = Math.abs(t.x - p.x) * x + Math.abs(t.z - p.z) * z;
    return room > 0.699 ? speed : way * Math.min(Math.abs(speed), Math.sqrt(2 * BRAKE * room));
  }

  /** How far round the head is from the feet. */
  private away(): number { return Math.atan2(Math.sin(this.yaw - this.facing), Math.cos(this.yaw - this.facing)); }

  private land(speed: number): void {
    const left = Math.floor(this.body.phase + 1e-6) % 2 === 0, { velocity: v, position: p } = this;
    let heading = this.facing, reach = 0, way = heading;
    if (speed > 0.3) {
      // Feet turn part of the way towards a sideways step, and not at all for a backward one.
      way = Math.atan2(-v.x, -v.z);
      const off = Math.atan2(Math.sin(way - this.yaw), Math.cos(way - this.yaw)), back = Math.abs(off) > 1.9;
      heading = this.yaw + (back ? 0 : Math.max(-0.6, Math.min(0.6, off)));
      reach = 0.4 * this.body.stride;
    }
    // The heel comes down ahead of the body, and beside its path.
    const side = left ? -0.1 : 0.1;
    this.foot.set(p.x + Math.cos(heading) * side - Math.sin(way) * reach, 0, p.z - Math.sin(heading) * side - Math.cos(way) * reach);
    this.ground.confine(this.foot);
    this.onStep?.({ x: this.foot.x, z: this.foot.z, heading, left });
  }

  private see(dt: number, turning: number, tilting: number): void {
    const p = this.position, m = this.motion, cam = this.camera;
    // Up a step the body goes in one push, not at once.
    const y = this.ground.height(p.x, p.z), rise = y - p.y;
    p.y = dt > 0 && Math.abs(rise) > 0.03 && Math.abs(rise) < 0.6 ? p.y + rise * (1 - Math.exp(-dt * 11)) : y;
    const o = this.gaze.update(dt, this.look, this.body, this.pitch, this.ground.sight?.(p, this.yaw, this.pitch) ?? 30, turning, tilting);
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), right = o.right * m, ahead = o.ahead * m;
    cam.position.set(p.x + c * right - s * ahead, p.y + EYE + o.up * m, p.z - s * right - c * ahead);
    cam.rotation.set(this.pitch + o.pitch * m, this.yaw + o.yaw * m, o.roll * m);
  }

  dispose(): void { this.stop.abort(); }
}
