import { Clock, Indoors } from './indoors';
import { loop } from './outdoors';
import { type Air, type Source, quirk } from './place';
import { Deck, Dial, type Row, type Shelf, clamp, smooth } from './shelf';

/** Seconds from one firing of the boiler in the cellar to the next. */
const ROUND = 135;

/**
 * Steam heat. The boiler fires, and one after the other the radiators are reached: first the pipe knocks, where steam runs into last hour's water, then the little valve at the end of the iron lets the
 * cold air out with a long hiss, until the steam itself is there and shuts it. Afterwards the iron ticks as it cools. All of them follow one boiler, each in its own turn; without power nothing is
 * lit again, and the hiss runs out by itself.
 */
export class Radiator extends Indoors {
  private hiss: AudioBufferSourceNode;
  private much: GainNode;
  private tone: BiquadFilterNode;
  private breath: Dial;
  private knocks: Deck<number>;
  /** Seconds into a round at which the steam is here, and how long the valve then stays open. */
  private turn: number;
  private stays: number;
  private next = 0;
  private open = false;
  /** When the closed valve is quite silent, and need not be worked out any more. */
  private shut = 0;
  /** Pressure in the pipes: it falls slowly once the flame is out. */
  private steam = 1;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 9.5);
    this.base = -44; this.close = -21; this.wall = [220, 400, 700, 1100]; this.mains = false;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.tone = ctx.createBiquadFilter(); this.tone.type = 'bandpass'; this.tone.frequency.value = 2900 + 1700 * quirk(source, 5); this.tone.Q.value = 0.7;
    this.hiss = loop(ctx, shelf, 'steam', 0.86 + 0.2 * quirk(source, 6), random());
    this.tone.connect(this.much).connect(this.input);
    this.breath = new Dial(this.much.gain, 0.5);
    this.knocks = new Deck([0, 1, 2, 3, 4, 5], random);
    this.turn = 9 + 88 * quirk(source, 2); this.stays = 13 + 12 * quirk(source, 3);
  }

  protected run({ now }: Air): void {
    const { random } = this, at = now % ROUND, since = at - this.turn;
    this.steam += (this.volts > 0.5 ? 1 : -1) * (this.volts > 0.5 ? 1 / 30 : 1 / 7) / 15;
    this.steam = clamp(this.steam);
    // It opens in a second, wavers with the pressure, and is shut at once.
    const open = since > 0 && since < this.stays && this.steam > 0.03, waver = 1 + 0.16 * Math.sin(now * 2.1) + 0.1 * Math.sin(now * 5.3 + 1);
    this.breath.set(open ? this.steam * waver * smooth(0, 1.6, since) * (0.55 + 0.45 * smooth(this.stays, this.stays * 0.4, since)) : 0, now);
    if (this.open && !open && this.steam > 0.3) this.cut1(this.shelf, 'knock', 0, now + 0.03, 0.05, 3.1);
    // Between two rounds it costs nothing.
    if (open && !this.shut) { this.hiss.connect(this.tone); this.shut = Infinity; } else if (!open && this.open) this.shut = now + 4; else if (!open && this.shut && now > this.shut) { this.hiss.disconnect(); this.shut = 0; }
    this.open = open;
    if (now < this.next) return;
    const knocking = since > -5.5 && since < 2.5 && this.steam > 0.5, cooling = since > this.stays + 3 && since < this.stays + 45;
    if (knocking) {
      // Louder as the water is driven on, then it is through.
      const how = smooth(-5.5, -1.5, since) * smooth(2.5, 0.5, since);
      this.cut1(this.shelf, 'knock', this.knocks.draw(), now + 0.03, (0.16 + 0.5 * how) * (0.6 + 0.6 * random()), 1.05 + 0.5 * quirk(this.source, 4) + 0.08 * random());
      this.next = now + (random() < 0.35 ? 0.16 + 0.08 * random() : 0.45 + 1.1 * random() ** 2);
    } else if (cooling || this.steam < 0.5) {
      this.cut1(this.shelf, 'knock', this.knocks.draw(), now + 0.03, 0.022 + 0.05 * random() ** 2, 2.5 + 1.1 * random());
      this.next = now + (1.6 + 7 * random() ** 1.6) * (1 + clamp((since - this.stays) / 60));
    } else this.next = now + 0.2;
  }

  override stop(): void { this.hiss.stop(); for (const n of [this.hiss, this.tone, this.much]) n.disconnect(); super.stop(); }
}

/** Her refrigerator, bought in 1950. It hums in its throat, and when it has had enough it shakes itself like a dog, everything in its door along with it. Then the kitchen is quiet, until it begins again. */
export class Icebox extends Indoors {
  private motor: AudioBufferSourceNode;
  private much: GainNode;
  private turns: { much: Dial; rate: Dial };
  private on = true;
  private due: number;
  private still = Infinity;

  /** Its hum, how fast that turns, how hard it shakes as it starts and stops and how fast; and how long it runs and rests, seconds at least and at most. */
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private how: { row: Row; rate: number; shake: number; quick: number; runs: [number, number]; rests: [number, number] } = { row: 'icebox', rate: 0.94, shake: 1, quick: 0.94, runs: [48, 88], rests: [40, 85] }, reach = 8.5) {
    super(ctx, out, source, reach);
    this.base = -34; this.close = -18; this.wall = [200, 400, 600, 900];
    // It does not simply stop with the mains.
    this.mains = false;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.motor = loop(ctx, shelf, how.row, how.rate, random());
    this.motor.connect(this.much).connect(this.input);
    this.turns = { much: new Dial(this.much.gain, 0.14), rate: new Dial(this.motor.playbackRate, 0.3) };
    this.turns.much.set(1, ctx.currentTime); this.turns.rate.set(how.rate, ctx.currentTime);
    this.due = ctx.currentTime + 22 + 24 * random();
  }

  private turn(on: boolean, now: number): void {
    const { rate, shake, quick } = this.how;
    this.on = on;
    if (on && this.still === 0) this.motor.connect(this.much);
    this.still = on ? Infinity : now + 2;
    this.cut1(this.shelf, 'icebox', on ? 1 : 2, now + 0.03, (on ? 0.75 : 1) * shake, quick);
    this.turns.much.set(on ? 1 : 0, now); this.turns.rate.set(on ? rate : rate * 0.8, now);
  }

  protected run({ now }: Air): void {
    const { random } = this;
    if (this.still && now > this.still) { this.motor.disconnect(); this.still = 0; }
    if (this.volts < 0.4) { if (this.on) this.turn(false, now); this.due = now + 5 + 6 * random(); return; }
    if (now < this.due) return;
    this.turn(!this.on, now);
    const [a, b] = this.on ? this.how.runs : this.how.rests;
    this.due = now + a + (b - a) * random();
  }

  override stop(): void { this.motor.stop(); this.motor.disconnect(); this.much.disconnect(); super.stop(); }
}

/** The one in the other house, twenty years younger: it hums a little higher, and when it stops one only notices that something has. */
export class Fridge extends Icebox {
  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, shelf, out, source, random, { row: 'fridge', rate: 1, shake: 0.3, quick: 1.32, runs: [70, 130], rests: [45, 80] }, 11);
    this.base = -32; this.close = -14;
  }
}

/** What is left of the fire: a tick now and then, and every half minute or so something in it gives way and settles with a sigh of ash. */
export class Embers extends Indoors {
  private ticks: Deck<number>;
  private falls: Deck<number>;
  private tick: number;
  private fall: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 6);
    this.base = -46; this.close = -10; this.wall = [300, 600, 900, 1600]; this.mains = false;
    const which = (what: string) => shelf.cuts('ember').flatMap((c, i) => (c.what === what ? [i] : []));
    this.ticks = new Deck(which('tick'), random); this.falls = new Deck(which('fall'), random);
    this.tick = ctx.currentTime + 1 + 2 * random(); this.fall = ctx.currentTime + 9 + 16 * random();
  }

  protected run({ now }: Air): void {
    const { random } = this;
    if (now >= this.fall) {
      this.cut1(this.shelf, 'ember', this.falls.draw(), now + 0.03, 0.5 + 0.4 * random(), 0.62 + 0.14 * random());
      this.fall = now + 24 + 34 * random(); this.tick = now + 0.35 + 0.3 * random();
      return;
    }
    if (now < this.tick) return;
    this.cut1(this.shelf, 'ember', this.ticks.draw(), now + 0.03, 0.1 + 0.6 * random() ** 3, 0.72 + 0.35 * random());
    this.tick = now + (random() < 0.3 ? 0.12 + 0.3 * random() : 1.2 + 6 * random() ** 1.5);
  }
}

/** The window she looked out of, behind its lace: one thin pane and a storm sash that never quite fitted. Wind finds the gap and hums in it, higher the harder it blows, and at the top of a gust the sash says so. */
export class Pane extends Indoors {
  private wind: AudioBufferSourceNode;
  private gap: BiquadFilterNode;
  private much: GainNode;
  private blows: { note: Dial; much: Dial };
  private rattle = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 5);
    this.base = -70; this.close = -13; this.mains = false;
    this.gap = ctx.createBiquadFilter(); this.gap.type = 'bandpass'; this.gap.Q.value = 3.2; this.gap.frequency.value = 420;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.wind = loop(ctx, shelf, 'draft', 1.12, random());
    this.wind.connect(this.gap).connect(this.much).connect(this.input);
    this.blows = { note: new Dial(this.gap.frequency, 0.6, true), much: new Dial(this.much.gain, 0.6) };
  }

  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * (air.home?.within ?? 0) }; }

  protected run({ now, gust }: Air): void {
    const { random } = this, blow = clamp((gust - 0.45) / 1.1);
    this.blows.note.set(380 + 420 * blow, now); this.blows.much.set(2 * blow ** 1.6, now);
    if (gust < 1.3 || now < this.rattle) return;
    for (let i = 0, t = now + 0.03; i < 2 + 3 * random(); i++, t += 0.05 + 0.07 * random()) this.cut1(this.shelf, 'knock', 0, t, (0.05 + 0.07 * random()) * (1 - 0.2 * i), 2.3 + 0.3 * random());
    this.rattle = now + 5 + 12 * random();
  }

  override stop(): void { this.wind.stop(); for (const n of [this.wind, this.gap, this.much]) n.disconnect(); super.stop(); }
}

/** Under the roof. The wind goes over the shingles a hand's breadth from one's ear, draws at the little door to the eaves, and at the top of a gust lets the wood say so. */
export class Eaves extends Indoors {
  private wind: AudioBufferSourceNode;
  private hollow: BiquadFilterNode;
  private much: GainNode;
  private blows: { note: Dial; much: Dial; rate: Dial };
  private next = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 9);
    this.base = -70; this.close = -13; this.thins = 11; this.mains = false;
    this.hollow = ctx.createBiquadFilter(); this.hollow.type = 'lowpass'; this.hollow.Q.value = 1.6; this.hollow.frequency.value = 260;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.wind = loop(ctx, shelf, 'draft', 0.6 + 0.12 * quirk(source, 1), random());
    this.wind.connect(this.hollow).connect(this.much).connect(this.input);
    this.blows = { note: new Dial(this.hollow.frequency, 0.7, true), much: new Dial(this.much.gain, 0.8), rate: new Dial(this.wind.playbackRate, 1.2) };
  }

  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * (air.home?.within ?? 0) }; }

  protected run({ now, gust }: Air): void {
    const { random, source, shelf } = this, blow = clamp((gust - 0.35) / 1.2);
    this.blows.note.set(200 + 380 * blow ** 1.3, now); this.blows.much.set(0.22 + 1.1 * blow ** 1.4, now); this.blows.rate.set(0.6 + 0.12 * quirk(source, 1) + 0.1 * blow, now);
    if (gust < 1.25 || now < this.next || !shelf.has('creak')) return;
    this.next = now + 14 + 30 * random();
    this.cut1(shelf, 'creak', Math.floor(random() * shelf.cuts('creak').length), now + 0.05, 0.1 + 0.08 * random(), 0.55 + 0.15 * random());
  }

  override stop(): void { this.wind.stop(); for (const n of [this.wind, this.hollow, this.much]) n.disconnect(); super.stop(); }
}

/** On his chest of drawers, still wound every night: small, quick and tinny. */
export class Alarm extends Clock {
  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, shelf, out, source, random, 5);
    this.size = 1.7; this.beat = 0.4; this.base = -22; this.close = -19;
  }
}
