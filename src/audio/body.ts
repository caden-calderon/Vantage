import { Deck, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

/** Your own coat and breath, at the edge of hearing. */
export class Body {
  private cloth: Deck<number>;
  private inhale: Deck<number>;
  private exhale: Deck<number>;
  private effort = 0;
  private next: number;
  private drawing = true;
  private last: number;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    const breaths = shelf.cuts('breath').map((c, i) => [c.in, i] as const);
    this.cloth = new Deck(shelf.cuts('cloth').map((_, i) => i), random);
    this.inhale = new Deck(breaths.filter((b) => b[0]).map((b) => b[1]), random);
    this.exhale = new Deck(breaths.filter((b) => !b[0]).map((b) => b[1]), random);
    this.last = ctx.currentTime;
    this.next = this.last + 1.5;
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

  update(who: Listener): void {
    const now = this.ctx.currentTime, dt = Math.min(0.5, now - this.last);
    this.last = now;
    // Out of breath after half a minute of hurrying, and slower to get it back.
    const load = smooth(1.4, 2.7, who.speed) + 0.12 * smooth(0.3, 1.2, who.speed);
    this.effort += (load - this.effort) * (1 - Math.exp(-dt / (load > this.effort ? 9 : 16)));
    if (now < this.next) return;
    const e = this.effort, index = (this.drawing ? this.inhale : this.exhale).draw();
    const length = this.play('breath', index, now + 0.02, db((this.drawing ? -23 : -21) + 11 * e + 2 * (this.random() - 0.5)), 0.86 + 0.75 * e + 0.08 * this.random(), (this.drawing ? 1500 : 950) + 900 * e, 0);
    this.next = now + length * (this.drawing ? 0.86 : 0.92) + (this.drawing ? 0.15 : 1.1 * (1 - e)) + 0.5 * this.random() * (1 - e);
    this.drawing = !this.drawing;
  }
}
