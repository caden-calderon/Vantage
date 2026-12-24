import { type Air, Place, fall, quirk, type Source } from './place';
import { Deck, type Row, type Shelf, db, release, smooth } from './shelf';

const AHEAD = 0.3;

/**
 * Behind a wall. From across the lawn only the bottom of a voice comes through; right at the glass it opens a little. The source stands some way into
 * the room, so whoever has their nose to the window is still two to four metres from it.
 */
abstract class Indoors extends Place {
  protected base = -10;
  protected by = 24;
  /** Hz: what the wall lets through from afar, and how much more the window does close by. */
  protected wall: [number, number, number, number] = [270, 760, 1100, 2200];

  protected heard({ at, keen, through }: Air) {
    const open = smooth(8.5, 2.6, at.d), [near, more, far, rest] = this.wall;
    return { loud: db(this.base + fall(at.d, 3, this.by)) * keen * through, near: near + more * open ** 1.4, far: far + rest * open };
  }

  protected cut1(shelf: Shelf, row: Row, index: number, when: number, loud: number, rate: number, from = 0): number {
    const cut = shelf.cuts(row)[index], source = shelf.source(this.ctx, row), gain = this.ctx.createGain(), skip = cut.for * from;
    source.playbackRate.value = rate;
    // Coming in halfway through a word would click.
    gain.gain.setValueAtTime(from ? 0 : loud, when);
    if (from) gain.gain.linearRampToValueAtTime(loud, when + 0.04);
    source.connect(gain).connect(this.input);
    release(source, gain);
    source.start(when, cut.at + skip, cut.for - skip);
    return (cut.for - skip) / rate;
  }
}

type Show = 'comedy' | 'film' | 'weather';

/** A television nobody is watching: people talking in no language, laughter in the right places. Made up as it goes, so it never comes round. */
export class Television extends Indoors {
  private lines: Map<number, Deck<number>>;
  private laughs: Deck<number>;
  private stings: Deck<number>;
  private show: Show;
  private cast: number[];
  private next = 0;
  private turn = 0;
  private until: number;
  private wakes = 0;
  private slow: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 17);
    const all = shelf.cuts('talk');
    this.lines = new Map([0, 1, 2, 3].map((who) => [who, new Deck(all.flatMap((c, i) => (c.who === who ? [i] : [])), random)]));
    this.laughs = new Deck(shelf.cuts('laugh').map((_, i) => i), random);
    this.stings = new Deck(shelf.cuts('sting').map((_, i) => i), random);
    this.show = (['comedy', 'film', 'comedy', 'weather'] as const)[Math.floor(quirk(source, 1) * 4)];
    this.cast = this.show === 'weather' ? [3] : this.show === 'film' ? [2, 1] : quirk(source, 2) < 0.5 ? [0, 1] : [1, 3];
    this.until = 2 + Math.floor(random() * 3);
    // A tube takes a second or two to warm.
    this.slow = 1.2 + 1.3 * quirk(source, 3);
    this.base = -12;
    this.wall = [290, 800, 1300, 2400];
    this.rise = 0.05;
  }

  protected override power(up: number, now: number): number {
    if (up < 0.1) { this.wakes = -1; return 0; }
    if (this.wakes < 0) this.wakes = now + this.slow;
    return now < this.wakes ? 0 : 1;
  }

  protected run({ now, up }: Air): void {
    const { random } = this;
    if (up <= 0) { this.next = 0; return; }
    if (this.next > now + AHEAD) return;
    // It was on before anyone listened, so the first thing heard is the rest of a sentence.
    const fresh = this.next === 0, when = Math.max(this.next, now + 0.02);
    const who = this.cast[this.turn % this.cast.length];
    let end = when + this.cut1(this.shelf, 'talk', this.lines.get(who)!.draw(), when, 0.85 + 0.3 * random(), 0.97 + 0.06 * random(), fresh ? 0.25 + 0.3 * random() : 0);
    this.until--;
    if (this.show === 'comedy') {
      if (random() < 0.8) this.turn++;
      end += 0.12 + 0.45 * random();
      if (this.until <= 0) {
        this.until = 2 + Math.floor(random() * 4);
        end += this.cut1(this.shelf, 'laugh', this.laughs.draw(), end - 0.3, 0.62 + 0.3 * random(), 0.96 + 0.08 * random()) - 1.2;
        if (random() < 0.16) end += 0.9 + this.cut1(this.shelf, 'sting', this.stings.draw(), end + 0.7, 0.8, 1);
      }
    } else if (this.show === 'film') {
      if (random() < 0.6) this.turn++;
      end += 0.4 + 3 * random() ** 2;
    } else end += 0.12 + 0.4 * random();
    this.next = end;
  }
}

/** A radio that has been playing old carols since the afternoon: records from before the Great War, one after the other. */
export class Radio extends Indoors {
  private playing: AudioBufferSourceNode | null = null;
  private next = 0;
  private order: number[];
  private offset: number;
  private whole: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, out, source, 62);
    const songs = shelf.cuts('song'), first = Math.floor(quirk(source, 1) * songs.length);
    this.order = songs.map((_, i) => (first + i) % songs.length);
    this.whole = songs.reduce((sum, c) => sum + c.for + Radio.PAUSE, 0);
    this.offset = quirk(source, 2) * songs[first].for * 0.8;
    this.base = -14;
    this.by = 17;
    this.wall = [380, 820, 1500, 2300];
    this.rise = 0.35;
  }

  private static PAUSE = 2.5;

  /** Of all that goes on indoors a tune is what the ear picks out first, so quiet brings it from much further off. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * air.keen ** 1.6, near: h.near + 130 * (air.keen - 1) }; }

  protected run({ now, up }: Air): void {
    // The station goes on whether anyone can hear it or not.
    if (up <= 0 || now < this.next) return;
    let t = (now + this.offset) % this.whole;
    for (const i of this.order) {
      const cut = this.shelf.cuts('song')[i];
      if (t < cut.for - 1) {
        this.end();
        const source = this.playing = this.shelf.source(this.ctx, 'song'), gain = this.ctx.createGain();
        gain.gain.setValueAtTime(0, now);
        gain.gain.linearRampToValueAtTime(1, now + 0.05);
        source.connect(gain).connect(this.input);
        release(source, gain);
        source.start(now, cut.at + t, cut.for - t);
        this.next = now + cut.for - t + 0.02;
        return;
      }
      if (t < cut.for + Radio.PAUSE) { this.next = now + cut.for + Radio.PAUSE - t; return; }
      t -= cut.for + Radio.PAUSE;
    }
  }

  private end(): void { try { this.playing?.stop(); } catch { /* it had ended already */ } this.playing = null; }
  override stop(): void { this.end(); super.stop(); }
}

/** A clock on a wall. It has a battery: when the street goes dark it is one of the few things that go on. */
export class Clock extends Indoors {
  private ticks: Deck<number>;
  private count = -1;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 9);
    this.ticks = new Deck(shelf.cuts('clock').map((_, i) => i), random);
    this.mains = false;
    this.base = -8;
    this.wall = [700, 2100, 2200, 3000];
  }

  protected run({ now }: Air): void {
    const phase = quirk(this.source, 1), count = Math.ceil(now + 0.02 - phase);
    if (count <= this.count || count + phase > now + AHEAD) return;
    this.count = count;
    // Tick, then tock.
    this.cut1(this.shelf, 'clock', this.ticks.draw(), count + phase, (count % 2 ? 0.8 : 1) * (0.92 + 0.16 * this.random()), count % 2 ? 0.9 : 1);
  }
}
