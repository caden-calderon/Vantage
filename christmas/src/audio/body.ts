import { Gait } from '../core/gait';
import { Deck, type Shelf, clamp, db, release } from './shelf';
import type { Listener } from './soundscape';

/** Decibels a breath is heard at, against its recording, at rest; and how many more when one has none to spare. */
const LOUD = { nose: [-22, 9], quick: [-20, 9], mouth: [-15, 5], run: [-14, 6], spent: [-14, 5] } as const;
type How = keyof typeof LOUD;
/** And what happens to one now and then. */
const NOW_AND_THEN = { sniff: -15, cough: -9, shiver: -17, hands: -15.5, sigh: -14, relief: -11.5, catch: -13 } as const;

/** Your own coat, and your breath inside the hood: there for whoever listens for it. */
export class Body {
  private cloth: Deck<number>;
  /** Half breaths so far, in and out. */
  private halves = NaN;
  private lately: number[] = [];
  private decks = new Map<string, Deck<number>>();

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    this.cloth = new Deck(shelf.cuts('cloth').map((_, i) => i), random);
    for (const what of ['sniff', 'cough', 'shiver', 'hands', 'catch']) this.decks.set(what, new Deck(shelf.cuts('breath').flatMap((k, i) => (k.what === what ? [i] : [])), random));
  }

  private play(row: 'cloth' | 'breath', index: number, when: number, loud: number, rate: number, tone: number, side: number, rise = 0, most = Infinity): number {
    const { ctx } = this, cut = this.shelf.cuts(row)[index], source = this.shelf.source(ctx, row);
    const dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = rate; dull.frequency.value = tone; dull.Q.value = 0.4; gain.gain.value = loud;
    if (rise) { gain.gain.setValueAtTime(0, when); gain.gain.linearRampToValueAtTime(loud, when + rise); }
    if (cut.for / rate > most) { gain.gain.setValueAtTime(loud, when + 0.62 * most); gain.gain.linearRampToValueAtTime(0, when + 1.02 * most); }
    pan.pan.value = side;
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

  /** One of a kind that takes about as long as is wanted, and that was not heard lately. */
  private fits(hows: How[], drawn: boolean, seconds: number): number {
    const off = (i: number) => Math.abs(Math.log(this.shelf.cuts('breath')[i].for / seconds)) + (this.lately.includes(i) ? 1.2 : 0) + 0.3 * this.random();
    const one = this.shelf.cuts('breath').flatMap((k, i) => (hows.includes(k.what as How) && !!k.in === drawn ? [[off(i), i] as const] : [])).reduce((a, z) => (z[0] < a[0] ? z : a))[1];
    this.lately.push(one); if (this.lately.length > 9) this.lately.shift();
    return one;
  }

  /** Heard as it is seen: in while the chest fills, out while it fogs the air ahead. `inside`: 0 in the cold to 1 in a warm room, where it is softer. */
  update(who: Listener, inside = 0): void {
    const part = who.breaths % 1, out = part >= Gait.INHALE, halves = Math.floor(who.breaths) * 2 + (out ? 1 : 0);
    if (halves === this.halves) return;
    const first = Number.isNaN(this.halves), { random, ctx } = this, now = ctx.currentTime + 0.02;
    this.halves = halves;
    // The sound woke up in the middle of one.
    if (first) return;
    const e = who.effort, whole = 1 / who.breathing, { nosein, noseout, need, depth, rare, ...long } = who.air ?? { nosein: e < 0.4, noseout: e < 0.25, need: e, depth: who.depth, rare: null, in: whole * Gait.INHALE, out: whole * (1 - Gait.INHALE), rest: 0 };
    const cold = 1 - inside, nose = out ? noseout : nosein, seconds = out ? long.out : long.in, soft = db(-2.5 * inside);
    if (rare && this.decks.get(rare) && out === !(rare === 'sniff' || rare === 'catch')) {
      this.play('breath', this.decks.get(rare)!.draw(), now, db(NOW_AND_THEN[rare] + 2 * (random() - 0.5)) * soft, 0.95 + 0.07 * random(), rare === 'sniff' ? 5200 : rare === 'cough' ? 3400 : 2600, 0);
      return;
    }
    const long_ = rare === 'sigh' || rare === 'relief', hows: How[] = nose ? (need > 0.12 && seconds < 1.25 ? ['nose', 'quick'] : ['nose']) : seconds < 1.35 ? ['run'] : seconds > 1.6 && need > 0.26 ? ['spent', 'mouth'] : ['mouth', 'run'];
    const index = this.fits(hows, !out, seconds), cut = this.shelf.cuts('breath')[index], [from, more] = LOUD[cut.what as How] ?? LOUD.mouth;
    // A little quicker or slower than it was; what is longer still is let go of early.
    const rate = clamp(cut.for / seconds, 0.82, 1.22) * (0.95 + 0.09 * random()), loud = long_ && out ? NOW_AND_THEN[rare] : from + more * need + 5 * (depth - 0.5);
    this.play('breath', index, now, db(loud - (out ? 0 : 1.5) + 1.5 * (random() - 0.5)) * soft, rate, (nose ? 2300 : 2000 + 1500 * need) * (0.8 + 0.45 * cold), 0, 0.04, seconds);
  }
}
