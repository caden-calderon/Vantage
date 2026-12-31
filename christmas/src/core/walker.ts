import { Vector3, type PerspectiveCamera } from 'three/webgpu';
import { type Steps, footing } from './footing';
import { BRISK, Gait, WALK } from './gait';
import { Gaze, type Look } from './gaze';

export interface Ground {
  /** Height of the walking surface, for somebody whose feet are at y. */
  height(x: number, z: number, y?: number): number;
  /** Clamp a position to where a body can stand, in place. Its y says on which floor. */
  confine(p: Vector3): void;
  /** Keep the eyes out of walls, in place: they are not quite where the body is. Its y is the feet's. */
  clear?(p: Vector3): void;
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
/** Treads a second, up and down, at ease and in a hurry. */
const UP = [1.95, 3.1], DOWN = [2.15, 3.4];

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
  /** 1 among steps, fading after them: how much the knees take up. */
  private soft = 0;
  /** Height of the floor under them: the eyes come after it with a push, and may still be a step lower. */
  private feet: number | undefined;
  private lastYaw = 0;
  private lastPitch = 0;
  private foot = new Vector3();
  private eyes = new Vector3();
  /** Which way the body last went, and the steps there. */
  private way = { x: 0, z: -1 };
  private steps: Steps = { y: 0, slope: 0, run: 0.28, stairs: 0, at: 0.5 };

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

  /** y: about how high, to say which floor of a house; without it, the lowest. */
  place(x: number, z: number, yaw: number, pitch: number, y?: number): void {
    this.feet = y;
    this.position.set(x, this.ground.height(x, z, y), z);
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
    const slope = (x: number, z: number) => this.ground.height(p.x + x * 0.4, p.z + z * 0.4, this.feet) - this.ground.height(p.x - x * 0.4, p.z - z * 0.4, this.feet);
    // On stairs it is the treads that say how fast: so many a second, whatever the legs would do on the flat.
    const on = this.under(going ? dx : this.way.x, going ? dz : this.way.z), stairs = on.stairs, climb = going && !stairs ? slope(dx, dz) / 0.8 : 0;
    const pace = (want.brisk ? BRISK : WALK) * Math.max(0.35, 1 - 1.3 * Math.max(0, climb)), treads = Math.min(pace, (on.slope >= 0 ? UP : DOWN)[want.brisk ? 1 : 0] * on.run);
    // A single doorstep hardly slows anybody.
    const speed = (pace + (treads - pace) * (stairs > 0.5 ? stairs : 0.5 * stairs)) * (1 - 0.3 * Math.max(0, -f) - 0.15 * Math.abs(r));
    const ex = dx * speed - vel.x, ez = dz * speed - vel.z, gap = Math.hypot(ex, ez);
    const was = Math.hypot(vel.x, vel.z);
    if (gap > 1e-4) {
      const most = (going ? PUSH : BRAKE) * (want.brisk ? 1.25 : 1) * dt, change = Math.min(gap * (1 - Math.exp(-dt * 6.5)), most) / gap;
      vel.x += ex * change; vel.z += ez * change;
      if (!going && Math.hypot(vel.x, vel.z) < 0.03) vel.set(0, 0, 0);
    }
    // Nobody walks flat into a wall: what of the speed goes against it is let off over the last stretch, then the legs stop as well. Along it one goes on.
    const free = Math.hypot(vel.x, vel.z);
    if (free > 1e-3) { this.near(vel); if (going) this.round(dx, dz, speed, dt); }
    const tx = p.x + vel.x * dt, tz = p.z + vel.z * dt;
    p.x = tx; p.z = tz;
    this.confine(p);
    const out = Math.hypot(p.x - tx, p.z - tz);
    if (out > 1e-6) { const nx = (p.x - tx) / out, nz = (p.z - tz) / out, into = vel.x * nx + vel.z * nz; if (into < 0) { vel.x -= nx * into; vel.z -= nz * into; } }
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
    if (now > 0.05) { const k = 1 - Math.exp(-dt * 10), x = this.way.x + (vel.x / now - this.way.x) * k, z = this.way.z + (vel.z / now - this.way.z) * k, l = Math.hypot(x, z); if (l > 0.2) { this.way.x = x / l; this.way.z = z / l; } else { this.way.x = vel.x / now; this.way.z = vel.z / now; } }
    const here = this.under(this.way.x, this.way.z), many = here.stairs > 0.5 ? here.stairs : 0;
    const along = many ? here.slope : now > 0.05 && !here.stairs ? slope(vel.x / now, vel.z / now) / 0.8 : 0;
    const landed = this.body.update(dt, { speed: now, push: Math.max(-4, Math.min(4, (now - was) / dt)), slope: along, stairs: many, run: here.run, at: here.at, turning, going: going && !blocked, pivoting: this.pivoting });
    if (landed) this.land(now);
    this.ground.wrap?.(p);
    this.see(dt, turning, tilting);
  }

  /** The steps along that way, from where the feet are. */
  private under(dx: number, dz: number): Steps {
    const p = this.position;
    return footing(this.ground.height, p.x, p.z, dx, dz, this.feet ?? p.y, this.steps);
  }

  /** By where the feet are: the eyes may still be coming up after them. */
  private confine(p: Vector3): void { const { y } = p; p.y = this.feet ?? y; this.ground.confine(p); p.y = y; }

  /** Takes off what is too fast against whatever stands ahead: legs must still be able to stop in the room left. What goes along it stays. */
  private near(vel: Vector3): void {
    const v = Math.hypot(vel.x, vel.z), p = this.position, far = Math.min(0.7, 0.12 + (v * v) / (2 * BRAKE) + 0.1), dx = vel.x / v, dz = vel.z / v, t = this.foot.set(p.x + dx * far, p.y, p.z + dz * far), x = t.x, z = t.z;
    this.confine(t);
    const back = Math.hypot(t.x - x, t.z - z);
    if (back < 1e-4) return;
    const nx = (t.x - x) / back, nz = (t.z - z) / back, against = -(dx * nx + dz * nz);
    if (against <= 0) return;
    const room = Math.max(0, against * far - back), into = against * v, most = Math.sqrt(2 * BRAKE * room);
    if (into > most) { vel.x += nx * (into - most); vel.z += nz * (into - most); }
  }

  /** Whether a body could stand `far` ahead this way and halfway there, having stepped `side` to the right first. */
  private open(dx: number, dz: number, far: number, side: number): boolean {
    const p = this.position, t = this.foot;
    for (const f of [0, 0.5, 1]) {
      const x = p.x - dz * side + dx * far * f, z = p.z + dx * side + dz * far * f;
      this.confine(t.set(x, p.y, z));
      if (Math.hypot(t.x - x, t.z - z) > 0.012) return false;
    }
    return true;
  }

  /** Past the corner of a table or into a doorway one does not aim: where a small step aside clears the way, the feet take it by themselves. */
  private round(dx: number, dz: number, speed: number, dt: number): void {
    if (this.open(dx, dz, 0.5, 0)) return;
    for (const side of [0.06, 0.12, 0.2, 0.3, 0.4]) {
      const right = this.open(dx, dz, 0.5, side), left = this.open(dx, dz, 0.5, -side);
      if (right === left) { if (right) return; continue; }
      const k = right ? 1 : -1, sx = -dz * k, sz = dx * k, want = Math.min(0.75, 0.6 * speed), has = this.velocity.x * sx + this.velocity.z * sz, more = Math.min(Math.max(0, want - has), 5 * dt);
      this.velocity.x += sx * more; this.velocity.z += sz * more;
      return;
    }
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
    this.foot.set(p.x + Math.cos(heading) * side - Math.sin(way) * reach, p.y, p.z - Math.sin(heading) * side - Math.cos(way) * reach);
    this.confine(this.foot);
    this.onStep?.({ x: this.foot.x, z: this.foot.z, heading, left });
  }

  private see(dt: number, turning: number, tilting: number): void {
    const p = this.position, m = this.motion, cam = this.camera;
    // Over steps the body goes in a slope; what is left of an edge it takes in the knees.
    this.feet = this.ground.height(p.x, p.z, this.feet);
    const { y } = this.under(this.way.x, this.way.z), rise = y - p.y;
    this.soft = dt > 0 && Math.abs(rise) < 0.6 ? this.soft + ((this.steps.stairs ? 1 : 0) - this.soft) * (1 - Math.exp(-dt * (this.steps.stairs ? 30 : 5))) : 0;
    const quick = Math.abs(rise) > 0.03 ? 16 : 16 + 400 * (1 - this.soft) ** 6;
    p.y = dt > 0 && Math.abs(rise) < 0.6 ? p.y + rise * (1 - Math.exp(-dt * quick)) : y;
    const o = this.gaze.update(dt, this.look, this.body, this.pitch, this.ground.sight?.(p, this.yaw, this.pitch) ?? 30, turning, tilting);
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), right = o.right * m, ahead = o.ahead * m;
    const e = this.eyes.set(p.x + c * right - s * ahead, this.feet, p.z - s * right - c * ahead);
    this.ground.clear?.(e);
    cam.position.set(e.x, p.y + EYE + o.up * m, e.z);
    cam.rotation.set(this.pitch + o.pitch * m, this.yaw + o.yaw * m, o.roll * m);
  }

  dispose(): void { this.stop.abort(); }
}
