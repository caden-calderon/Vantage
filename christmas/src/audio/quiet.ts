import { Goes, Indoors, TURNING } from './indoors';
import { type Air, type Source, quirk } from './place';
import { Deck, Dial, type Shelf, clamp, smooth } from './shelf';

/** A record that has run out: the needle goes round in the last groove, a tick at every turn, until somebody lifts it. Without power the plate takes some seconds to stand, and with it goes on from there. */
export class Runout extends Goes {
  private turns: Dial;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, shelf, out, source, 'runout');
    this.ends = 1.3;
    this.turns = new Dial(this.round.playbackRate, 1.1);
  }

  protected override run({ up, now }: Air): void { this.turns.set(up > 0.5 ? TURNING : 0.25, now); }
}

/** Seconds from one time the water is warmed to the next, and how long it runs. */
const ROUND = 170, RUNS = 45;

/** Warm water in a finned pipe behind a long steel cover. There is no hiss and no knocking: only the metal, that ticks along the skirting while it grows, and more slowly as it shrinks again. */
export class Baseboard extends Indoors {
  private ticks: Deck<number>;
  private next = 0;
  /** What is left of the warmth, once nothing is lit any more. */
  private warm = 1;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 7);
    this.base = -60; this.close = -31; this.wall = [220, 400, 700, 1100]; this.mains = false;
    this.ticks = new Deck([0, 1, 2, 3, 4, 5, 6, 7, 8], random);
  }

  protected run({ now }: Air): void {
    const { random } = this, since = (now - 7 * quirk(this.source, 2) + ROUND) % ROUND;
    this.warm = clamp(this.warm + (this.volts > 0.5 ? 1 / 20 : -1 / 60) / 15);
    if (now < this.next) return;
    const grows = since < RUNS, much = grows ? smooth(-2, 6, since) * smooth(RUNS + 8, RUNS * 0.4, since) : smooth(RUNS + 75, RUNS, since);
    if (much * this.warm > 0.05) this.cut1(this.shelf, 'duct', this.ticks.draw(), now + 0.03, (grows ? 0.55 : 0.3) * (0.2 + 0.8 * random() ** 2) * this.warm, 1.5 + 0.7 * random());
    this.next = now + (grows ? 0.7 + 3.4 * random() ** 1.5 : 2.5 + 8 * random() ** 1.4) / (0.35 + 0.65 * much);
  }
}
