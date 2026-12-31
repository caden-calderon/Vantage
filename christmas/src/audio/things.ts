import { Engine } from './engine';
import { Indoors } from './indoors';
import { loop } from './outdoors';
import { type Air, type Kind, Place, type Source, fall, quirk } from './place';
import { Deck, type Row, type Shelf, db, release, smooth } from './shelf';

/** Which of a row's sounds are called that. */
export const called = (shelf: Shelf, row: Row, what: string): number[] => shelf.cuts(row).flatMap((c, i) => (c.what === what ? [i] : []));

/** What has been done tonight, `HOUSE/deed` (world/deeds.ts). */
export type Done = ReadonlySet<string>;

/** How little may lie between, in walls, for whoever stands in the same room or its doorway; and how much for whoever has left it. */
const HERE = 0.32, AWAY = 0.6;

/** Something in a house that speaks because somebody has come into its room, and not before. */
export abstract class Greets extends Indoors {
  private inside = false;
  private since = -Infinity;
  /** Seconds one has to have been gone before it does so again. */
  protected rest = 30;

  protected run(air: Air): void {
    const { home, now } = air, apart = home && home.within > 0.4 ? home.apart : 9;
    if (!this.inside && apart < HERE) { this.inside = true; if (now - this.since > this.rest) { this.since = now; this.comes(air); } }
    else if (this.inside && apart > AWAY) { this.inside = false; this.since = Math.max(this.since, now - this.rest + 6); this.goes(air); }
    if (this.inside) this.stays(air);
  }

  protected comes(_air: Air): void { /* says nothing */ }
  protected stays(_air: Air): void { /* nor now */ }
  protected goes(_air: Air): void { /* nor now */ }
}

/** Something done once, somewhere in a house: heard from wherever one is just then, through whatever lies between; gone when it is over. */
export class Event extends Indoors {
  readonly until: number;
  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, sounds: Said[], now: number, private clear = 1) {
    super(ctx, out, source, 60);
    this.mains = false; this.close = -9; this.thins = 12; this.base = -26; this.wall = [300, 700, 900, 1800];
    // It takes its place in the house in a fifth of a second, and what is as short as a flash would be over by then.
    this.until = 0.5 + Math.max(...sounds.filter((s) => shelf.has(s.row)).map((s) => {
      const i = s.what === undefined ? s.which ?? 0 : called(shelf, s.row, s.what)[s.which ?? 0], at = now + 0.6 + (s.after ?? 0);
      this.cut1(shelf, s.row, i, at, db(s.loud ?? 0), s.rate ?? 1);
      return at + shelf.cuts(s.row)[i].for / (s.rate ?? 1);
    }), now);
  }
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, near: Math.min(11000, h.near * this.clear), far: Math.min(11000, h.far * this.clear) }; }
  protected run(): void { /* it is under way */ }
}
/** One sound of it: from which row, how it is called there, so many seconds after the first; decibels. */
export interface Said { row: Row; what?: string; which?: number; after?: number; loud?: number; rate?: number }

/** His board on the long wall: a lamp changes, a relay falls to. */
export const BOARD = [8.35, 2, 1.2] as const, CLICK: Said = { row: 'power', what: 'relay', loud: -4, rate: 1.9, after: 0.1 };

/** What is heard when something has been done, by `HOUSE/deed`: where in the house (right, back, up over its floor), and what. */
/** `clear`: how much more of the treble finds its way here than round other corners, for what one would not know without it: paper behind a wall is a mouse. */
export const HAPPENS: Record<string, { at: readonly [number, number, number]; says: Said[]; clear?: number; board?: true; then?: readonly [kind: Kind, right: number, back: number, up: number] }> = {
  // One is outside by then: the lamp's glass pops, what feeds it sings itself full again, and the camera pushes out what it has seen.
  'party/flash': { at: [2.05, 5.7, 1.43], says: [{ row: 'guests', what: 'flash', loud: 13 }, { row: 'guests', what: 'motor', after: 1.15, loud: 0 }] },
  // Somebody has eaten it standing.
  'party/cake': { at: [-4.4, 1.9, 0.8], says: [{ row: 'guests', what: 'glass', loud: -9, rate: 1.5, after: 1.6 }] },
  // Upstairs one hears it come through the floor, and goes down to look.
  'candles/up': { at: [-2, 6, 0.6], says: [{ row: 'study', what: 'case', loud: 14 }] },
  // Somebody has come in behind one, and is overhead now; and the sixth clock goes with the other five.
  ...Object.fromEntries(['snack', 'star found', 'bitten', 'packet sent', 'packet found'].map((deed) => [`engineer/${deed}`, { at: BOARD, says: [CLICK], clear: 1.5 }])),
  'engineer/home': { at: [-0.6, 6, 3], board: true, then: ['clock', 7.44, 5.1, 1.9], says: [{ row: 'study', what: 'case', loud: 1, rate: 1.5, after: 0.3 }, { row: 'wood', which: 2, after: 4.6, loud: -3, rate: 0.62 }, { row: 'wood', which: 6, after: 5.3, loud: -5, rate: 0.6 }] },
  // Paper, folded over once; and then the scissors are laid down.
  'ladder/wrapped': { at: [-4.9, 5.9, 0.6], clear: 3.2, says: [{ row: 'meanwhile', what: 'paper', loud: 9, after: 0.9 }, { row: 'meanwhile', what: 'paper', which: 1, loud: 7, after: 2.6 }, { row: 'meanwhile', what: 'scissors', loud: 9, after: 5.1 }] },
  // A ring and a stroke. Slower than this, or duller, and it is a dog.
  'ladder/somebody drew': { at: [-4.6, 2.1, 1.35], clear: 3.4, says: [{ row: 'meanwhile', what: 'finger', loud: 6, rate: 1.4, after: 1 }, { row: 'meanwhile', what: 'finger', which: 1, loud: 4, rate: 1.5, after: 1.95 }] },
  // Foil, and no more: neither door nor step nor car. Whoever eats it is not heard.
  'ladder/she was home': { at: [2.6, 1.6, 0.8], clear: 3.2, says: [{ row: 'meanwhile', what: 'foil', loud: 9, after: 1.2 }] },
  // Where nobody is at home: her door goes the rest of the way in the draught, and the shop's bell over it just touches.
  'dark/draught': { at: [-4.4, 3.6, 1.2], clear: 1.4, says: [{ row: 'meanwhile', what: 'door', loud: -11, rate: 0.92, after: 0.1 }, { row: 'chime', which: 0, loud: -23, rate: 2.35, after: 3.1 }] },
  // At the young couple's, always from a room one is not in: two knocks on wood, a bolt that has been found, a second mug.
  'couple/built': { at: [-8.1, 2.2, 0.5], clear: 2.4, says: [{ row: 'meanwhile', what: 'mallet', loud: 11, after: 1.3 }, { row: 'meanwhile', what: 'mallet', which: 1, loud: 10, rate: 1.01, after: 1.92 }] },
  'couple/fetched': { at: [-8.4, 2, 0.25], clear: 1.1, says: [{ row: 'meanwhile', what: 'bolt', loud: 6, after: 1.1 }] },
  'couple/poured': { at: [5.35, 7.15, 0.92], clear: 1.3, says: [{ row: 'meanwhile', what: 'mug', loud: 7, after: 1.4 }] },
  // A thing no heavier than an egg, set down on wood in the next room; and a dry tick on a pane.
  'ladder/he goes out': { at: [-3.2, 0.2, 0.6], says: [{ row: 'study', what: 'tick', loud: -4, rate: 2.6, after: 0.7 }, { row: 'study', what: 'tock', loud: -6, rate: 2.9, after: 1.5 }, { row: 'yard', what: 'crack', loud: -13, rate: 1.8, after: 2.3 }] },
  'ladder/he goes up': { at: [-3.4, -0.4, 1.9], says: [{ row: 'study', what: 'tick', loud: -5, rate: 2.7, after: 0.8 }, { row: 'study', what: 'tock', loud: -6, rate: 2.8, after: 1.35 }, { row: 'study', what: 'tick', loud: -8, rate: 3, after: 1.9 }, { row: 'scuff', which: 0, loud: -13, rate: 0.55, after: 3.1 }] },
};

/** The receiver on the low table: a thin breath of static, as its lamps rise, every two seconds, until somebody has gone and looked in on the room it listens to. Then nothing at all. */
export class Babyphone extends Indoors {
  private node: AudioBufferSourceNode;
  private much: GainNode;
  private thin: BiquadFilterNode;
  private next = 0;
  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private done: Done) {
    super(ctx, out, source, 8);
    this.speaks(); this.base = -70; this.close = -9; this.thins = 19; this.rise = 0.05;
    this.node = loop(ctx, shelf, 'static', 0.9, 0.6); this.much = ctx.createGain(); this.thin = ctx.createBiquadFilter();
    this.much.gain.value = 0; this.thin.type = 'bandpass'; this.thin.frequency.value = 1900; this.thin.Q.value = 0.6;
    this.node.connect(this.thin).connect(this.much).connect(this.input);
  }
  protected run({ now }: Air): void {
    if (now < this.next || this.done.has('ladder/looked in')) return;
    const g = this.much.gain, long = 0.5 + 0.2 * this.random();
    g.setTargetAtTime(0.7 + 0.3 * this.random(), now, 0.16); g.setTargetAtTime(0, now + long, 0.24);
    this.next = now + 1.9 + 0.5 * this.random();
  }
  override stop(): void { this.node.stop(); for (const n of [this.node, this.thin, this.much]) n.disconnect(); super.stop(); }
}

// --- At the party (party.ts has its tune)

/** The amplifier, that nobody has switched off: the mains sings in it, and its loudspeaker breathes. */
export class Amp extends Indoors {
  private wire: OscillatorNode;
  private air: AudioBufferSourceNode;
  private little: GainNode;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, out, source, 11);
    this.base = -60; this.close = -27; this.thins = 20; this.wall = [200, 300, 700, 900]; this.rise = 0.5; this.ends = 0.25;
    this.wire = ctx.createOscillator(); this.air = shelf.source(ctx, 'static'); this.little = ctx.createGain();
    this.wire.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(12), new Float32Array([0, 0.35, 1, 0.12, 0.42, 0.08, 0.3, 0.05, 0.16, 0.04, 0.1, 0.06])));
    this.wire.frequency.value = 60;
    const cut = shelf.cuts('static')[0]; this.air.loop = true; this.air.loopStart = cut.at + 0.08; this.air.loopEnd = cut.at + cut.for - 0.08; this.little.gain.value = db(-16);
    this.wire.connect(this.input); this.air.connect(this.little).connect(this.input);
    this.wire.start(); this.air.start(0, cut.at + 0.1);
  }
  protected run(): void { /* as long as there is power */ }
  override stop(): void { this.wire.stop(); this.air.stop(); this.wire.disconnect(); this.air.disconnect(); this.little.disconnect(); super.stop(); }
}

/** Ice in a tin tub. It gives as soon as somebody is there, and then now and then. */
export class Tub extends Greets {
  private lumps: Deck<number>;
  private next = Infinity;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private rate = 1) {
    super(ctx, out, source, 9);
    this.mains = false; this.base = -56; this.close = -25;
    this.lumps = new Deck(called(shelf, 'guests', 'ice'), random);
  }
  protected override comes({ now }: Air): void { this.next = now + 1.2 + 1.5 * this.random(); }
  protected override stays({ now }: Air): void {
    if (now < this.next) return;
    this.next = now + 11 + 12 * this.random();
    this.cut1(this.shelf, 'guests', this.lumps.draw(), now + 0.02, 0.5 + 0.5 * this.random(), this.rate * (0.82 + 0.2 * this.random()));
  }
}

/** A pan is set down as one comes to the door, and its lid runs round and round until it lies: the first time. Whoever comes back finds it still, and hears a glass at most. */
export class Pan extends Greets {
  private rang = false;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) { super(ctx, out, source, 16); this.mains = false; this.base = -34; this.close = -4; this.rest = 45; }
  protected override comes({ now }: Air): void {
    const { shelf, random } = this;
    if (this.rang) { if (random() < 0.6) this.cut1(shelf, 'guests', called(shelf, 'guests', 'glass')[Math.floor(3 * random())], now + 0.1, 0.35, 0.95 + 0.2 * random()); return; }
    this.rang = true;
    this.cut1(shelf, 'guests', called(shelf, 'guests', 'pan')[0], now + 0.02, 0.8, 0.96);
    // It has been going round for a while: only its end is left.
    this.cut1(shelf, 'guests', called(shelf, 'guests', 'lid')[0], now + 0.3, 0.6, 1.12, 0.3);
  }
}

/**
 * The receiver hangs beside the telephone, and the line is open. Whoever puts an ear to it hears a room that is not in this house: nobody in it, and a clock. It is the grandmother's, and it strikes
 * for whoever has stood there long enough to know it again.
 */
export class Receiver extends Indoors {
  private hush: AudioBufferSourceNode;
  private low: BiquadFilterNode;
  private dull: BiquadFilterNode;
  private little: GainNode;
  private ticks: Deck<number>;
  private count = -1;
  private stood = 0;
  /** How much of whoever listens is at the other end by now, 0 to 1: the party has only the other ear. */
  static ear = 0;
  private struck = false;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 2.9);
    // The telephone company has batteries of its own.
    this.mains = false; this.base = -80; this.close = -7; this.thins = 34; this.wall = [300, 300, 900, 900];
    this.low = ctx.createBiquadFilter(); this.dull = ctx.createBiquadFilter(); this.little = ctx.createGain();
    this.low.type = 'highpass'; this.low.frequency.value = 330; this.low.Q.value = 0.9; this.dull.type = 'lowpass'; this.dull.frequency.value = 2900; this.dull.Q.value = 1.1;
    this.little.gain.value = db(-3);
    this.hush = loop(ctx, shelf, 'static', 0.8, 0.3);
    this.hush.connect(this.little).connect(this.low).connect(this.dull).connect(this.input);
    this.ticks = new Deck(shelf.cuts('clock').map((_, i) => i), random);
  }

  private wire(row: Row, i: number, at: number, loud: number, rate: number): void {
    const { ctx, shelf } = this, node = shelf.source(ctx, row), gain = ctx.createGain(), cut = shelf.cuts(row)[i];
    node.playbackRate.value = rate; gain.gain.value = loud; node.connect(gain).connect(this.low); release(node, gain); node.start(at, cut.at, cut.for);
  }

  protected run({ now, home, at }: Air): void {
    const count = Math.ceil(now + 0.02);
    if (count > this.count) { this.count = count; this.wire('clock', this.ticks.draw(), count, (count % 2 ? 0.24 : 0.32) * (0.85 + 0.3 * this.random()), 0.66 * (count % 2 ? 0.9 : 1)); }
    const there = (home?.far ?? at.d) < 1.1;
    Receiver.ear += ((there ? 1 : 0) - Receiver.ear) * 0.06;
    if (this.struck || !there) { this.stood = now; return; }
    if (now - this.stood > 9 && this.shelf.has('chime')) { this.struck = true; this.wire('chime', 1, Math.ceil(now) + 0.3, db(-10), 0.445); }
  }
  override stop(): void { Receiver.ear = 0; this.hush.stop(); for (const n of [this.hush, this.little, this.low, this.dull]) n.disconnect(); super.stop(); }
}

/** The clockwork in a camera, twice a second, for as long as somebody stands before it; and never again once it has seen what it waited for. */
export class Selftimer extends Greets {
  private count = 0;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private done: Done) { super(ctx, out, source, 9); this.mains = false; this.base = -60; this.close = -21; this.rest = 0; }
  protected override stays({ now }: Air): void {
    const n = Math.ceil(now * 2);
    if (n <= this.count || this.done.has('party/flash')) return;
    this.count = n;
    this.cut1(this.shelf, 'study', called(this.shelf, 'study', n % 2 ? 'tick' : 'tock')[0], n / 2 + 0.02, 0.8, 3.1);
  }
}

/** Seconds from one sign of them to the next, and until when it is quiet: one for the whole house. */
const SIGNS = [24, 30];
let quiet = 0;
/** Next door somebody puts down a glass, or pushes a chair back: only while one walks, never in the room one is in, never in one that can be seen into, and never a voice or a step. */
export class Nextdoor extends Indoors {
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) { super(ctx, out, source, 17); this.mains = false; this.base = -60; this.close = -11; if (quiet > ctx.currentTime + 60) quiet = 0; }
  protected run({ now, home, moves }: Air): void {
    if (!home || home.within < 0.6 || now < quiet || !moves || home.apart < 0.7 || home.apart > 2.4 || this.random() > 0.05) return;
    quiet = now + SIGNS[0] + SIGNS[1] * this.random();
    const chair = this.random() < 0.3, all = called(this.shelf, 'guests', chair ? 'chair' : 'glass');
    this.cut1(this.shelf, 'guests', all[Math.floor(this.random() * all.length)], now + 0.05, chair ? 0.8 : 0.9, 0.92 + 0.14 * this.random());
  }
}

// --- At the two teachers'

/** A clock as tall as a man: one beat a second, brass in an oaken case. The wall behind it is a board; whoever stands on the other side of that has it at his ear. */
export class Tallclock extends Indoors {
  private count = -1;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) { super(ctx, out, source, 13); this.mains = false; this.base = -25; this.close = -13; this.thins = 13; this.wall = [420, 1100, 1400, 2200]; }
  protected override heard(air: Air) {
    const h = super.heard(air), { home, at } = air;
    if (!home) return h;
    // Straight through the boards, for whom it is nearer than round by the door.
    const through = db(this.close - 4 + fall(at.d, 0.8, 17)) * home.within;
    return through > h.loud ? { loud: through, near: 620, far: 900 } : h;
  }
  protected run({ now }: Air): void {
    const phase = quirk(this.source, 1), count = Math.ceil(now + 0.02 - phase);
    if (count <= this.count || count + phase > now + 0.3) return;
    this.count = count;
    this.cut1(this.shelf, 'study', called(this.shelf, 'study', count % 2 ? 'tock' : 'tick')[0], count + phase, (count % 2 ? 0.8 : 1) * (0.94 + 0.12 * this.random()), count % 2 ? 0.96 : 1);
  }
}

/** She turns a leaf as one comes in. Who bends over her chair sees nothing move. */
export class Page extends Greets {
  private leaves: Deck<number>;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) { super(ctx, out, source, 9); this.mains = false; this.base = -60; this.close = -13; this.leaves = new Deck(called(shelf, 'study', 'page'), random); }
  protected override comes({ now, home, at }: Air): void { if ((home?.far ?? at.d) > 1.5) this.cut1(this.shelf, 'study', this.leaves.draw(), now + 0.35 + 0.5 * this.random(), 0.9, 0.95 + 0.1 * this.random()); }
}

/** Behind the books: a nib that writes for less than a second, and stops. Once. */
export class Pen extends Greets {
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) { super(ctx, out, source, 7); this.mains = false; this.base = -70; this.close = -13; this.rest = 1e9; }
  protected override comes({ now }: Air): void { this.cut1(this.shelf, 'study', called(this.shelf, 'study', 'pen')[0], now + 0.05, 1, 0.94); }
}

// --- At the signalman's

/** Who has slept on the floor above since seven. Once in a visit, when somebody stands at the foot of the stairs by the red signal, she turns over: a blanket, then the springs. Nothing else of her is ever heard. */
const TURNED = new WeakSet<Source>();
export class Sleeper extends Indoors {
  private stood = 0;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) { super(ctx, out, source, 9); this.mains = false; }
  /** Through boards and plaster, and down the stairs. */
  protected override heard({ at, home }: Air) { return { loud: db(-12 + fall(at.d, 1.7, 20)) * (home?.within ?? 0), near: 620, far: 1300 }; }
  protected run({ now, at, home, moves }: Air): void {
    if (TURNED.has(this.source)) return;
    if (!home || home.within < 0.6 || at.flat > 1.15 || moves || !this.shelf.has('meanwhile')) { this.stood = 0; return; }
    this.stood ||= now;
    if (now - this.stood < 0.7) return;
    TURNED.add(this.source);
    this.cut1(this.shelf, 'meanwhile', called(this.shelf, 'meanwhile', 'blanket')[0], now + 0.05, 0.9, 0.94);
    this.cut1(this.shelf, 'meanwhile', called(this.shelf, 'meanwhile', 'springs')[0], now + 0.75, 1.1, 0.9);
  }
}

/** The box under his layout. It hums as long as there is current, and lets go of one track and takes the next whenever the engine has come so far. */
export class Relay extends Indoors {
  private wire: OscillatorNode;
  private little: GainNode;
  private block = -1;
  private clicks: number[];
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 8);
    this.base = -62; this.close = -30; this.thins = 20; this.wall = [200, 300, 700, 900]; this.rise = 0.06; this.ends = 0.05;
    this.wire = ctx.createOscillator(); this.little = ctx.createGain(); this.little.gain.value = 0.16;
    this.wire.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(6), new Float32Array([0, 1, 0.3, 0.45, 0.1, 0.12])));
    this.wire.frequency.value = 120; this.wire.connect(this.little).connect(this.input); this.wire.start();
    this.clicks = shelf.cuts('power').flatMap((c, i) => (c.what === 'relay' ? [i] : []));
  }
  protected run({ now, up }: Air): void {
    const e = Engine.now;
    if (!e || up < 0.5 || e.rolling < 0.1) return;
    // Metres of his own world: from one signal to the next a little over two.
    const block = Math.floor((e.x + 500) / 2.3) * 1000 + Math.floor((e.z + 500) / 2.3);
    if (block === this.block) return;
    if (this.block >= 0) this.clicks.slice(0, 2).forEach((i, k) => this.cut1(this.shelf, 'power', i, now + 0.03 + 0.16 * k, db(8 - 4 * k), 2.1 + 0.25 * k + 0.1 * this.random()));
    this.block = block;
  }
  override stop(): void { this.wire.stop(); this.wire.disconnect(); this.little.disconnect(); super.stop(); }
}

// --- Behind the houses

/** A fire as large as an arm is long, under the sky: nothing answers it but the snow. A log settles now and then. */
export class Campfire extends Place {
  private flames: AudioBufferSourceNode[];
  private falls: Deck<number>;
  private next: number;
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 22);
    this.mains = false;
    // Two of them, one of them slower, and it is as large again as the one in the hearth.
    this.flames = [loop(ctx, shelf, 'fire', 0.86, 0.2), loop(ctx, shelf, 'fire', 0.6, 0.7)];
    for (const f of this.flames) f.connect(this.input);
    this.falls = new Deck(shelf.cuts('ember').flatMap((c, i) => (c.what === 'fall' ? [i] : [])), random);
    this.next = ctx.currentTime + 8;
  }
  protected heard({ at, through }: Air) { return { loud: db(-2 + fall(at.d, 1.4, 17)) * through, near: 900 + 7000 * smooth(20, 1.5, at.d) ** 1.5, far: 9000 }; }
  protected run({ now }: Air): void {
    if (now < this.next || !this.shelf.has('ember')) return;
    this.next = now + 14 + 22 * this.random();
    const { ctx, shelf } = this, node = shelf.source(ctx, 'ember'), gain = ctx.createGain(), cut = shelf.cuts('ember')[this.falls.draw()];
    node.playbackRate.value = 0.62 + 0.15 * this.random(); gain.gain.value = 1.1;
    node.connect(gain).connect(this.input); release(node, gain); node.start(now + 0.02, cut.at, cut.for);
  }
  override stop(): void { for (const f of this.flames) { f.stop(); f.disconnect(); } super.stop(); }
}

/** How something out there answers to the wind: from which row, how it is called, how fast it is played; from how far, metres, and how loud a step away, decibels; seconds between, and how hard it has to blow. `soon`: seconds until the first, once one has come. */
interface Blown { row: Row; what: string; rate: [number, number]; reach: number; loud: number; every: [number, number]; gust: number; soon: number; tone?: number; again?: [chance: number, after: number] }
const BLOWN = {
  // An old piano's frame among the roses: one low note, and long after it perhaps another.
  back_harp: { row: 'yard', what: 'harp', rate: [1.5, 1.5], reach: 26, loud: 6, every: [16, 24], gust: 0.95, soon: 1.2 },
  // Paper round a bulb, painted as the Earth; and the line it hangs on against its pole.
  back_lantern: { row: 'yard', what: 'paper', rate: [0.7, 0.9], reach: 12, loud: -10, every: [5, 9], gust: 1.05, soon: 1 },
  back_line: { row: 'yard', what: 'crack', rate: [1.7, 2.1], reach: 13, loud: -12, every: [3, 8], gust: 0.9, soon: 2, again: [0.6, 0.42] },
  // Four pails of ice with a candle in each.
  back_ice: { row: 'yard', what: 'crack', rate: [0.6, 0.95], reach: 12, loud: -2, every: [9, 14], gust: 0, soon: 1.5, again: [0.35, 0.16] },
  back_chain: { row: 'yard', what: 'chain', rate: [0.72, 0.9], reach: 16, loud: -8, every: [8, 12], gust: 1, soon: 1.4 },
  // White, at the height of a hand; it gives between its posts.
  back_rope: { row: 'yard', what: 'rope', rate: [0.55, 0.75], reach: 12, loud: -7, every: [9, 14], gust: 1, soon: 1.6 },
  back_glass: { row: 'glass', what: 'ball', rate: [0.55, 0.75], reach: 9, loud: -6, every: [10, 16], gust: 1.05, soon: 2 },
  // Bags of paper with a candle in each, along a walk.
  bags: { row: 'yard', what: 'paper', rate: [1.15, 1.5], reach: 8, loud: -7, every: [5, 12], gust: 1.1, soon: 1 },
  candles_bell_rope: { row: 'yard', what: 'rope', rate: [0.8, 1], reach: 13, loud: -8, every: [8, 13], gust: 1, soon: 1.2 },
} satisfies Partial<Record<Kind, Blown>>;

/** What the wind finds in the harp: G, D under it and D over it, half tones from the recorded ones (C sharp, G, D sharp) at one and a half times their speed. */
const TUNED = [-1, 0, 4];

/** Whatever hangs or stands behind a house and is moved by nothing but the wind. */
export class Wind extends Place {
  static has(kind: Kind): kind is keyof typeof BLOWN { return kind in BLOWN; }
  static row(kind: keyof typeof BLOWN): Row { return BLOWN[kind].row; }
  private how: Blown;
  private ones: Deck<number>;
  private next: number;
  private rung = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    const how: Blown = BLOWN[source.kind as keyof typeof BLOWN];
    super(ctx, out, source, how.reach);
    this.how = how; this.mains = false;
    this.ones = new Deck(called(shelf, how.row, how.what), random);
    this.next = ctx.currentTime + how.soon;
  }

  protected heard({ at, through }: Air) { const { loud, reach } = this.how; return { loud: db(loud + fall(at.d, 1.5, 19)) * through, near: 1100 + 6000 * smooth(reach, 1.5, at.d), far: 7000 }; }

  protected run({ now, gust }: Air): void {
    const { how, random } = this;
    // The first does not wait for a gust: whoever has come should hear that there is something.
    if (now < this.next || (this.rung && gust < how.gust)) return;
    this.next = now + how.every[0] + (how.every[1] - how.every[0]) * random();
    this.rung++;
    const i = this.ones.draw(), rate = how.what === 'harp' ? how.rate[0] * 2 ** (TUNED[called(this.shelf, how.row, how.what).indexOf(i)] / 12) : how.rate[0] + (how.rate[1] - how.rate[0]) * random();
    this.say(i, now + 0.02, (0.55 + 0.45 * random()) * Math.min(1.2, 0.6 + 0.4 * gust), rate);
    if (how.again && random() < how.again[0]) this.say(this.ones.draw(), now + how.again[1] * (0.8 + 0.5 * random()), 0.45, rate * 1.06);
    // Under the school's bell the rope is not alone: once in a while the clapper just touches.
    if (this.source.kind === 'candles_bell_rope' && this.shelf.has('chime') && (this.rung === 2 || random() < 0.2)) this.ring(now + 0.5);
  }

  private say(i: number, at: number, loud: number, rate: number): void {
    const { ctx, shelf, how } = this, node = shelf.source(ctx, how.row), gain = ctx.createGain(), cut = shelf.cuts(how.row)[i];
    node.playbackRate.value = rate; gain.gain.value = loud;
    node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at, cut.for);
  }

  private ring(at: number): void {
    const { ctx, shelf } = this, node = shelf.source(ctx, 'chime'), gain = ctx.createGain(), cut = shelf.cuts('chime')[0];
    node.playbackRate.value = 1.62; gain.gain.value = 0.09; node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at, Math.min(cut.for, 4));
  }
}
