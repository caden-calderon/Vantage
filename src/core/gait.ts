/** How a body carries its head: pure motion, no input and no camera, so it can be plotted as well as watched. */

export const WALK = 1.35;
export const BRISK = 2.7;

/** Steps a second. Fits treadmill measurements (Hirasaki 1999): 1.4 at 0.6 m/s, 2.0 at a walk, 2.5 at 2.2 m/s. */
export const cadence = (speed: number) => 1.9 * Math.pow(Math.max(speed, 0.02) / WALK, 0.46);

const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const soft = (x: number, most: number) => most * Math.tanh(x / most);

function chance(i: number, seed: number): number {
  let h = Math.imul(i, 374761393) + Math.imul(seed, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (((h ^ (h >>> 16)) >>> 0) / 4294967296) * 2 - 1;
}

/** Smooth wandering between -1 and 1 that never repeats, about `t` turns a second. */
export function wander(t: number, seed: number): number {
  const i = Math.floor(t), f = t - i, s = f * f * f * (f * (f * 6 - 15) + 10);
  return chance(i, seed) * (1 - s) + chance(i + 1, seed) * s;
}

export interface Motion {
  /** Metres a second over the ground, and the rate it is changing along the way of travel. */
  speed: number; push: number;
  /** Rise of the ground along the way of travel. */
  slope: number;
  /** Radians a second the view is turning, left positive. */
  turning: number;
  /** Wants to keep moving. */
  going: boolean;
  /** Feet are shuffling round to face where the head already looks. */
  pivoting: boolean;
}

export class Gait {
  /** Counted in steps: a foot lands on every whole number. Even is left. */
  phase = 0;
  /** Where the head is from standing upright, metres: to the right, up, and ahead. */
  readonly head = { right: 0, up: 0, ahead: 0 };
  /** Radians. Roll to the left is positive, a nod down negative. */
  roll = 0;
  nod = 0;
  /** 0 at rest to 1 out of breath. */
  effort = 0;
  /** Breaths taken so far: breathing in up to INHALE of each, out for the rest. */
  breaths = 0;
  /** Seconds this body has lived; everything slow wanders on it. */
  age = 0;
  /** Metres from one foot to the next at the present speed. */
  stride = 0;

  /** Effort when the present breath began. */
  private tired = 0;
  private carry = 0;
  private carrying = 0;
  private bend = 0;
  private glance = 0;
  private wasGoing = false;
  private moving = 0;

  static readonly INHALE = 0.4;

  /** Moves on by dt. True when a foot lands during it. */
  update(dt: number, m: Motion): boolean {
    this.age += dt;
    const before = Math.floor(this.phase + 1e-6), settled = !m.going && !m.pivoting && m.speed < 0.3;
    const pace = m.pivoting || (settled && this.phase - before > 1e-6) ? Math.max(m.speed, 0.45) : m.speed;
    this.stride = m.speed / cadence(m.speed);
    let landed = false;
    if (!settled) {
      this.phase += cadence(pace) * dt;
      landed = Math.floor(this.phase) > before;
    } else if (this.phase - before > 1e-6) {
      // The last step brings the feet together.
      const next = this.phase + Math.max(cadence(m.speed), 1.7) * dt;
      landed = next >= before + 1;
      this.phase = landed ? before + 1 : next;
    }

    // Moving from standing to walking and back is a shift of the whole body, so nothing below may jump with speed.
    const ease = 1 - Math.exp(-dt * 5);
    this.moving += (Math.max(pace, 0) - this.moving) * ease;
    const v = this.moving, walking = smooth(0, 0.5, v), running = smooth(1.6, 2.6, v), up = Math.max(0, m.slope), down = Math.max(0, -m.slope);

    // Legs as an inverted pendulum, flattened by knees and ankles; no two steps quite alike.
    const span = v / cadence(v), leg = 0.9;
    const arc = Math.min(0.064, 0.62 * (leg - Math.sqrt(leg * leg - Math.min(0.3, (span * span) / 4)))) * (1 + 1.6 * up + 0.9 * down);
    const k = Math.floor(this.phase + 1e-6), f = this.phase - k, turn = 2 * Math.PI * f;
    const step = (i: number, seed: number) => 1 + 0.06 * chance(i, seed) + (i % 2 ? 0.025 : -0.025);
    const uneven = step(k, 3) + (step(k + 1, 3) - step(k, 3)) * smooth(0, 1, f);
    // Lowest exactly as the foot lands. The second harmonic makes the landing firmer than the crest.
    const firm = 0.07 + 0.03 * running;
    const bob = 0.5 * arc * uneven * (-Math.cos(turn) + firm * (Math.cos(2 * turn) - 1) * -1 - 1.25);
    // Over the standing foot at mid step: left after a left landing.
    const side = Math.sin(Math.PI * this.phase);
    const sway = -(0.021 - 0.009 * running) * walking * (1 + 2 * up) * (0.94 + 0.06 * wander(this.phase * 0.5, 5)) * side;
    const surge = 0.008 * walking * Math.sin(turn);

    // The trunk is carried on by its own weight when the legs push off or brake.
    const spring = 6.5, want = m.push > 0 ? 0.35 * m.push : -0.75 * m.push;
    const steps = Math.max(1, Math.ceil(dt / 0.01)), h = dt / steps;
    for (let i = 0; i < steps; i++) {
      this.carrying += (want - spring * spring * this.carry - 2 * 0.62 * spring * this.carrying) * h;
      this.carry += this.carrying * h;
    }

    // Eyes drop to the snow for the first steps.
    if (m.going && !this.wasGoing && v < 0.4) this.glance = 1;
    this.wasGoing = m.going;
    this.glance *= Math.exp(-dt * 1.1);
    const look = this.glance * (1 - this.glance) * 4;

    const lean = Math.max(-2.5, Math.min(2.5, m.turning)) * Math.min(v, 2.2);
    this.bend += (lean - this.bend) * (1 - Math.exp(-dt * 4.5));

    // Breath follows the work slowly, and stays with you after a run.
    const work = Math.min(1, 0.09 * v * v * (1 + 5 * up) + (m.going ? 0.04 : 0));
    this.effort += (work - this.effort) * (1 - Math.exp(-dt / (work > this.effort ? 11 : 22)));
    const breath = Math.floor(this.breaths);
    this.breaths += dt * this.breathing;
    if (Math.floor(this.breaths) > breath) this.tired = this.effort;
    const chest = this.lungs() * (0.0035 + 0.007 * this.effort);

    // Nobody stands still: weight drifts from foot to foot.
    const rest = 1 - 0.55 * walking, t = this.age;
    this.head.right = sway + rest * (0.007 * wander(t * 0.22, 11) + 0.0025 * wander(t * 0.7, 12)) + 0.014 * walking * wander(t * 0.3, 13) - soft(0.012 * this.bend, 0.03);
    this.head.up = bob + chest - 7 * this.carry * this.carry;
    this.head.ahead = surge + this.carry + rest * (0.008 * wander(t * 0.19, 14) + 0.002 * wander(t * 0.6, 15));
    this.roll = soft(0.0021 * walking * (1 - 0.4 * running) * side + 0.0042 * this.bend + 0.0008 * wander(t * 0.25, 16), 0.0062);
    this.nod = -0.017 * look - 0.16 * Math.max(0, this.carry) * (m.push < 0 ? 1 : 0.3) + 0.0011 * (this.lungs() - 0.5) * (1 + this.effort) - 0.05 * up * walking;
    return landed;
  }

  /** Breaths a second: 12 a minute at rest, 32 when spent. */
  get breathing(): number { return 0.2 + 0.34 * this.effort; }

  /**
   * How deep this breath is, 0 to 1: how much of it shows in the cold and how well it is heard. At rest about half are
   * too shallow to show, evenly mixed; with work every one does. It only changes between breaths, while no air moves.
   */
  depth(): number {
    const k = Math.floor(this.breaths), own = (k * 0.618034 + 0.62 + 0.09 * chance(k, 21)) % 1, work = smooth(0.03, 0.5, this.tired);
    return smooth(0.42, 0.75, own + 0.55 * work) * (0.6 + 0.4 * work) * (0.75 + 0.25 * own);
  }

  /** How full the lungs are, 0 to 1. */
  lungs(): number {
    const b = this.breaths % 1, I = Gait.INHALE;
    return b < I ? 0.5 - 0.5 * Math.cos((Math.PI * b) / I) : 0.5 + 0.5 * Math.cos((Math.PI * (b - I)) / (1 - I));
  }

  /** How hard air is leaving, 0 to 1. */
  exhaling(): number {
    const b = this.breaths % 1, I = Gait.INHALE;
    return b < I ? 0 : Math.sin((Math.PI * (b - I)) / (1 - I)) ** 0.7;
  }

  /** Standing at ease, mid breath. */
  rest(): void {
    this.phase = this.breaths = this.effort = this.tired = this.age = this.carry = this.carrying = this.bend = this.glance = this.moving = 0;
    this.wasGoing = false;
    this.head.right = this.head.up = this.head.ahead = this.roll = this.nod = this.stride = 0;
  }
}
