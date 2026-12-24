import { Gait, wander } from './gait';

/** eyes: you are there. video: you filmed it on a phone. */
export type Look = 'eyes' | 'video';

/** What to add to where the visitor looks: metres to the right, up and ahead, and radians. */
export interface Offset { right: number; up: number; ahead: number; yaw: number; pitch: number; roll: number }

const cap = (x: number, most: number) => most * Math.tanh(x / most);

/**
 * The same body seen two ways. Eyes counter-turn so that whatever is looked at holds still, and only nearer and
 * farther things slide past it. A phone in the hand has its turning smoothed out by the stabiliser, not quite all of it.
 */
export class Gaze {
  readonly offset: Offset = { right: 0, up: 0, ahead: 0, yaw: 0, pitch: 0, roll: 0 };
  /** Metres to what the eyes are resting on. */
  private near = 30;
  private swing = 0;
  private swung = 0;
  private dip = 0;
  private dipped = 0;

  update(dt: number, look: Look, body: Gait, pitch: number, sight: number, turning: number, tilting: number): Offset {
    const o = this.offset, { right, up, ahead } = body.head, t = body.age;
    this.near *= Math.exp(Math.log(Math.min(60, Math.max(2.4, sight)) / this.near) * (1 - Math.exp(-dt * 5)));
    if (look === 'eyes') {
      o.right = right; o.up = up; o.ahead = ahead;
      // The reflex is quick but not perfect.
      const held = 0.96 / this.near, across = up * Math.cos(pitch) - ahead * Math.sin(pitch);
      o.pitch = body.nod - Math.atan(across * held) + 0.0008 * wander(t * 0.33, 21);
      o.yaw = Math.atan((right * held) / Math.max(0.3, Math.cos(pitch))) + 0.001 * wander(t * 0.27, 22);
      o.roll = body.roll;
      return o;
    }
    // Arms take up some of the bounce. The wrist runs on a little at the end of a pan, then comes back.
    this.swing += (Math.max(-3, Math.min(3, turning)) * 0.012 - this.swing) * (1 - Math.exp(-dt * 7));
    this.swung += (this.swing - this.swung) * (1 - Math.exp(-dt * 3));
    this.dip += (Math.max(-3, Math.min(3, tilting)) * 0.01 - this.dip) * (1 - Math.exp(-dt * 7));
    this.dipped += (this.dip - this.dipped) * (1 - Math.exp(-dt * 3));
    const pace = Math.min(1, up < 0 ? -up / 0.03 : 0), half = Math.PI * body.phase, full = 2 * half;
    // No two steps shake the hand alike, and now and then the stabiliser has it all.
    const busy = 0.4 + 0.6 * pace, loose = 0.75 + 0.75 * wander(t * 0.8, 37), slack = 0.8 + 0.7 * wander(t * 0.6, 38);
    o.right = right * 0.85; o.up = up * 0.7 - 0.1; o.ahead = ahead + 0.12;
    // What the stabiliser leaves of each step arrives late.
    o.pitch = body.nod * 0.4 + this.dip - this.dipped + pace * loose * 0.0015 * Math.sin(full - 0.9)
      + busy * 0.0026 * wander(t * 1.3, 31) + 0.0075 * wander(t * 0.21, 32) + 0.001 * body.lungs();
    o.yaw = this.swing - this.swung + pace * slack * 0.002 * Math.sin(half - 0.7) + busy * 0.003 * wander(t * 1.1, 33) + 0.009 * wander(t * 0.17, 34);
    o.roll = cap(pace * 0.0015 * Math.sin(half - 0.5) + busy * 0.0009 * wander(t * 0.9, 35) + 0.0032 * wander(t * 0.16, 36) + body.roll * 0.35, 0.0065);
    return o;
  }

  reset(): void { this.swing = this.swung = this.dip = this.dipped = 0; this.near = 30; }
}
