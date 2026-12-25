import { uniform } from 'three/tsl';

/** How many times nearer the long end of the lens brings things: 12 on nearly every camcorder of the time. */
export const MOST = 12;
/** Seconds the motor takes from one end to the other at full speed, and how soon it is up to speed. */
const WHOLE = 4.2, STIFF = 14;
/** Seconds of motor for one notch of the wheel, and the most that can be waiting. */
const NOTCH = 0.24, WAITING = 0.9;

/**
 * The zoom rocker under the first two fingers. The wheel does not move the lens, it holds the rocker down for a moment; a small motor does the rest, takes a moment to start, runs at one speed and stops with a click at either end.
 * Each second it brings things nearer by the same factor, so its travel is even on the ear and on the eye.
 */
export class Zoom {
  /** 0 the wide end, 1 the long one. */
  at = 0;
  /** -1 to 1: how fast the motor turns, outward positive. */
  speed = 0;
  /** What the lens loses of its light on the way out: some two thirds of a stop short of two. */
  readonly dim = uniform(1);
  /** Share of the motor's speed: some cameras had a rocker that felt how hard it was pressed. */
  pace = 1;
  onEnd: ((which: -1 | 1) => void) | null = null;
  private held = 0;

  /** The wheel, in notches; up brings things nearer. */
  press(notches: number): void {
    const way = Math.sign(notches);
    if (way !== Math.sign(this.held)) this.held = 0;
    this.held = way * Math.min(WAITING, Math.abs(this.held) + Math.min(3, Math.abs(notches)) * NOTCH);
  }

  /** The rocker kept down for this frame, as a finger does it. */
  hold(way: number): void { this.held = way * 0.02; }

  update(dt: number): void {
    const way = Math.sign(this.held), stuck = (way > 0 && this.at >= 1) || (way < 0 && this.at <= 0);
    if (stuck) this.held = 0;
    this.speed += ((stuck ? 0 : way) - this.speed) * (1 - Math.exp(-dt * STIFF));
    if (!this.held && Math.abs(this.speed) < 0.01) this.speed = 0;
    this.held = way * Math.max(0, Math.abs(this.held) - dt);
    const was = this.at;
    this.at = Math.min(1, Math.max(0, this.at + (this.speed * this.pace * dt) / WHOLE));
    if (this.at !== was && (this.at === 0 || this.at === 1)) { this.onEnd?.(this.at ? 1 : -1); this.speed = this.held = 0; }
    this.dim.value = 1 - 0.52 * this.at * this.at;
  }

  /** How many times nearer things are now. */
  get times(): number { return MOST ** this.at; }
}
