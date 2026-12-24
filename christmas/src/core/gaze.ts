import { Gait, wander } from './gait';

/** eyes: you are there. video: you filmed it, a camcorder of about a kilo at your eye. */
export type Look = 'eyes' | 'video';

/** What to add to where the visitor looks: metres to the right, up and ahead, and radians. */
export interface Offset { right: number; up: number; ahead: number; yaw: number; pitch: number; roll: number }

/** The camcorder. How stiffly it is pulled to where one wants to look, a second, how soon it settles there, and how much of a turn it takes along at once. Softer than this, a mouse feels late. */
const SPRING = 11, DAMP = 0.68, FOLLOW = 0.7;
/** The share of a sudden start or stop that its weight keeps to itself at first. */
const HEFT = 0.3;
/** Radians: slow sway of the aim, what each step does to it, and the tremor of cold hands. Seen through a lens this narrow a little is plenty. */
const SWAY = 0.009, STEP = 0.0016, TREMOR = 0.00028;

const limit = (x: number, most: number) => Math.max(-most, Math.min(most, x));
const cap = (x: number, most: number) => most * Math.tanh(x / most);

/**
 * The same body seen two ways. Eyes counter-turn so that whatever is looked at holds still, and only nearer and
 * farther things slide past it. A camcorder rests on the brow and in both hands: no stabiliser worth the name, but
 * its own weight.
 */
export class Gaze {
  readonly offset: Offset = { right: 0, up: 0, ahead: 0, yaw: 0, pitch: 0, roll: 0 };
  /** Metres to what the eyes are resting on. */
  private near = 30;
  /** Where the camera points from where the eye wants it, and how fast that is changing. */
  private yaw = 0;
  private yawing = 0;
  private tip = 0;
  private pitching = 0;
  private panned = 0;
  private tilted = 0;

  update(dt: number, look: Look, body: Gait, pitch: number, sight: number, turning: number, tilting: number): Offset {
    const o = this.offset, { right, up, ahead } = body.head, t = body.age;
    this.near *= Math.exp(Math.log(Math.min(60, Math.max(2.4, sight)) / this.near) * (1 - Math.exp(-dt * 5)));
    if (look === 'eyes') {
      this.lower();
      o.right = right; o.up = up; o.ahead = ahead;
      // The reflex is quick but not perfect.
      const held = 0.96 / this.near, across = up * Math.cos(pitch) - ahead * Math.sin(pitch);
      o.pitch = body.nod - Math.atan(across * held) + 0.0008 * wander(t * 0.33, 21);
      o.yaw = Math.atan((right * held) / Math.max(0.3, Math.cos(pitch))) + 0.001 * wander(t * 0.27, 22);
      o.roll = body.roll;
      return o;
    }
    // Both hands and a brow hold it: it goes where the head goes, up and down as well, but its weight keeps it from turning as quickly.
    const steps = Math.max(1, Math.ceil(dt / 0.012)), h = dt / steps, pan = limit(turning, 4), tilt = limit(tilting, 4);
    this.yawing -= HEFT * (pan - this.panned); this.pitching -= HEFT * (tilt - this.tilted); this.panned = pan; this.tilted = tilt;
    for (let i = 0; i < steps; i++) {
      this.yawing += (-SPRING * SPRING * this.yaw - 2 * DAMP * SPRING * (this.yawing + (1 - FOLLOW) * pan)) * h; this.yaw += this.yawing * h;
      this.pitching += (-SPRING * SPRING * this.tip - 2 * DAMP * SPRING * (this.pitching + (1 - FOLLOW) * tilt)) * h; this.tip += this.pitching * h;
    }
    const pace = Math.min(1, up < 0 ? -up / 0.03 : 0), half = Math.PI * body.phase, full = 2 * half;
    // No two steps shake it alike. Held still it sways slowly, and a small tremor never quite leaves the hands.
    const loose = 0.75 + 0.6 * wander(t * 0.8, 37), slack = 0.8 + 0.6 * wander(t * 0.6, 38), busy = 0.55 + 0.45 * pace;
    o.right = right * 0.95 + 0.03; o.up = up * 0.85 - 0.02; o.ahead = ahead + 0.1;
    o.pitch = body.nod * 0.7 + cap(this.tip, 0.08) + STEP * pace * loose * Math.sin(full - 1.1) + SWAY * (0.75 * wander(t * 0.23, 32) + 0.4 * busy * wander(t * 0.9, 31)) + 0.0016 * body.lungs() + TREMOR * wander(t * 7.3, 39);
    o.yaw = cap(this.yaw, 0.09) + 1.2 * STEP * pace * slack * Math.sin(half - 0.9) + SWAY * (wander(t * 0.19, 34) + 0.45 * busy * wander(t * 0.8, 33)) + TREMOR * wander(t * 6.7, 40);
    // Few people hold one level.
    o.roll = cap(0.004 * wander(t * 0.11, 36) + 0.0011 * busy * wander(t * 0.7, 35) + 0.0018 * pace * Math.sin(half - 0.7) + body.roll * 0.6, 0.0085);
    return o;
  }

  /** Nobody holds a camera now, so the next one to do so starts from rest. */
  private lower(): void { this.yaw = this.yawing = this.tip = this.pitching = this.panned = this.tilted = 0; }

  reset(): void { this.lower(); this.near = 30; }
}
