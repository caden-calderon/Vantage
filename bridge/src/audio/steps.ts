import { noise2 } from '../core/random';
import { Deck, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

const LEVEL = db(-5.5);
/** Decibels off the treble of every step: the recordings were made with the microphone at the boot, and crunch more than one's own do from up here. */
const SOFT = -6;
/** Metres a second of an ordinary walk. */
const WALK = 1.35;

/**
 * Boots in snow. Each step is two real ones laid over each other: the heel going in, then the ball of another step rolling
 * over it a moment later. Which snow they come from depends on the spot: trodden lanes in the middle, deep and clean by the railings.
 */
export class Steps {
  private decks: Record<'deep' | 'packed' | 'quick' | 'scuff', Deck<number>>;
  private fastest = 0;
  private landed = -1;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    const deck = (row: Row) => new Deck(shelf.cuts(row).map((_, i) => i), random);
    this.decks = { deep: deck('deep'), packed: deck('packed'), quick: deck('quick'), scuff: deck('scuff') };
  }

  private spread(by: number): number { return 1 + (this.random() - 0.5) * 2 * by; }

  /** 0 on trodden snow, 1 where nobody walks, in patches of a pace or two. */
  private depth(x: number, z: number): number {
    return smooth(0.9, 2.1, Math.abs(x) + (noise2(x * 1.4 + 90, z * 0.8 + 700) - 0.5) * 0.9);
  }

  private crunch(row: 'deep' | 'packed' | 'quick' | 'scuff', when: number, loud: number, rate: number, bright: number, side: number, from = 0, until = 9): void {
    const { ctx } = this, cut = this.shelf.cuts(row)[this.decks[row].draw()];
    const source = this.shelf.source(ctx, row), tone = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    const skip = cut.for * from, length = Math.min((cut.for - skip) / rate, until + 0.1);
    source.playbackRate.value = rate;
    tone.type = 'highshelf'; tone.frequency.value = 1900; tone.gain.value = bright + SOFT;
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud * LEVEL, when + (from ? 0.035 : 0.009));
    // Lifted off before the next one lands, so each step keeps its own shape.
    if (until < length) gain.gain.setTargetAtTime(0, when + until * 0.72, until * 0.13);
    pan.pan.value = clamp(side, -0.6, 0.6);
    source.connect(tone).connect(gain).connect(pan).connect(this.out);
    release(source, tone, gain, pan);
    source.start(when, cut.at + skip, length * rate);
  }

  land(step: { x: number; z: number; left: boolean }, who: Listener): void {
    const now = this.ctx.currentTime, { random } = this;
    const pace = who.speed / WALK, brisk = smooth(1.25, 1.8, pace), deep = this.depth(step.x, step.z);
    // First and last steps are only half taken.
    const effort = 0.4 + 0.6 * smooth(0.25, 1, pace) + 0.12 * brisk;
    const side = ((step.x - who.x) * Math.cos(who.yaw) - (step.z - who.z) * Math.sin(who.yaw)) * 1.7;
    const foot = step.left ? 0.985 : 1.02;
    const main = random() < deep ? 'deep' : random() < brisk * 0.85 ? 'quick' : 'packed';
    const over = random() < deep ? 'deep' : random() < 0.5 * brisk ? 'quick' : 'packed';
    const until = (main === 'deep' ? 0.42 : 0.5) - 0.24 * brisk, roll = (0.125 - 0.06 * brisk) * this.spread(0.25);
    const soft = main === 'deep' ? db(-1) : 1;
    this.crunch(main, now, effort * soft * this.spread(0.28), foot * this.spread(0.055) * (1 + 0.05 * brisk), 1.5 * (random() - 0.5) + 2 * brisk - 1.5 * deep, side, 0, until);
    this.crunch(over, now + roll, effort * 0.5 * this.spread(0.35), foot * this.spread(0.08) * 1.05, 1 + 3 * (random() - 0.5), side * 1.2, 0.12 + random() * 0.18, until - roll + 0.04);
    this.landed = now;
  }

  /** A step that is not yours: bare, soft and dull, some way behind. */
  follow(step: { x: number; z: number }, who: Listener): void {
    const dx = step.x - who.x, dz = step.z - who.z, side = (dx * Math.cos(who.yaw) - dz * Math.sin(who.yaw)) / Math.max(1, Math.hypot(dx, dz));
    this.crunch('deep', this.ctx.currentTime + 0.12 + 0.1 * this.random(), db(-7.5) * this.spread(0.25), 0.9 * this.spread(0.06), -11 - SOFT, side * 0.6, 0.05, 0.4);
  }

  /** Coming to a stop, the feet are drawn together. */
  update(who: Listener): void {
    const now = this.ctx.currentTime;
    this.fastest = Math.max(who.speed, this.fastest * 0.985);
    if (this.fastest > 0.8 && who.speed < 0.4) {
      const hard = clamp(this.fastest / WALK, 0.6, 1.5), deep = this.depth(who.x, who.z), when = Math.max(now, this.landed + 0.2) + 0.05;
      this.crunch('scuff', when, db(-10) * hard, this.spread(0.1) * 0.95, -7, (this.random() - 0.5) * 0.3, 0, 0.4);
      this.crunch(deep > 0.5 ? 'deep' : 'packed', when + 0.2 + this.random() * 0.1, 0.34 * hard, 0.94 * this.spread(0.05), -4, (this.random() - 0.5) * 0.3, 0.1, 0.35);
      this.fastest = 0;
    }
  }
}
