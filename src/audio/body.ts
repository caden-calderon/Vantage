import { Gait } from '../core/gait';
import { Deck, type Shelf, clamp, db, release } from './shelf';
import type { Listener } from './soundscape';

/** Your own coat and breath, at the edge of hearing. */
export class Body {
  private cloth: Deck<number>;
  private inhale: Deck<number>;
  private exhale: Deck<number>;
  /** Half breaths so far, in and out. */
  private halves = 0;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    const breaths = shelf.cuts('breath').map((c, i) => [c.in, i] as const);
    this.cloth = new Deck(shelf.cuts('cloth').map((_, i) => i), random);
    this.inhale = new Deck(breaths.filter((b) => b[0]).map((b) => b[1]), random);
    this.exhale = new Deck(breaths.filter((b) => !b[0]).map((b) => b[1]), random);
  }

  private play(row: 'cloth' | 'breath', index: number, when: number, loud: number, rate: number, tone: number, side: number): number {
    const { ctx } = this, cut = this.shelf.cuts(row)[index], source = this.shelf.source(ctx, row);
    const dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = rate; dull.frequency.value = tone; dull.Q.value = 0.4; gain.gain.value = loud; pan.pan.value = side;
    source.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(source, dull, gain, pan);
    source.start(when, cut.at, cut.for);
    return cut.for / rate;
  }

  /** Sleeve against side with every step, a little before the foot is down on the other. */
  swing(left: boolean, speed: number): void {
    const pace = clamp(speed / 2.7), rate = 0.85 + 0.35 * pace + 0.12 * this.random();
    this.play('cloth', this.cloth.draw(), this.ctx.currentTime + 0.1 * this.random(), db(-19 + 8 * pace + 4 * (this.random() - 0.5)), rate, 1500 + 1300 * pace, left ? 0.22 : -0.22);
  }

  /** Heard as it is seen: in while the chest fills, out while it fogs the air ahead. */
  update(who: Listener): void {
    const part = who.breaths % 1, out = part > Gait.INHALE, halves = Math.floor(who.breaths) * 2 + (out ? 1 : 0);
    if (halves === this.halves) return;
    this.halves = halves;
    const e = who.effort, index = (out ? this.exhale : this.inhale).draw();
    // Quick enough to be over before the next half begins.
    const room = (out ? 1 - Gait.INHALE : Gait.INHALE) / (0.23 + 0.32 * e), whole = this.shelf.cuts('breath')[index].for;
    const rate = Math.min(1.9, Math.max(0.86 + 0.75 * e + 0.08 * this.random(), (0.92 * whole) / room));
    this.play('breath', index, this.ctx.currentTime + 0.02, db((out ? -21 : -23) + 11 * e + 2 * (this.random() - 0.5)), rate, (out ? 950 : 1500) + 900 * e, 0);
  }
}
