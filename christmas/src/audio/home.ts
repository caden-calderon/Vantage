import { Indoors } from './indoors';
import { loop } from './outdoors';
import { type Air, type Source, type Threshold, round } from './place';
import { Deck, Dial, type Shelf, clamp, db, grains, release, smooth } from './shelf';
import type { Listener } from './soundscape';
import { type Lot, into } from './stories';

/**
 * The furnace in its cupboard. Now and then a relay falls to, the gas lights with a soft whoomp, and when it is warm enough the fan comes on in every room;
 * the sheet metal in the walls ticks as it stretches, and again, longer, when it is left to cool.
 */
export class Blower extends Indoors {
  private fan: AudioBufferSourceNode;
  private much: GainNode;
  private fanned: { much: Dial; rate: Dial };
  private ticks: Deck<number>;
  private thuds: Deck<number>;
  private state: 'cold' | 'lit' | 'blowing' = 'cold';
  private due: number;
  private tick = Infinity;
  /** Until when metal is still changing its size, and how long that takes. */
  private settles = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 17);
    this.base = -34; this.close = -15; this.wall = [160, 200, 500, 700];
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.fan = loop(ctx, shelf, 'blower', 0.7, random());
    this.fan.connect(this.much).connect(this.input);
    this.fanned = { much: new Dial(this.much.gain, 1.3), rate: new Dial(this.fan.playbackRate, 1.4) };
    this.fanned.much.set(0, ctx.currentTime); this.fanned.rate.set(0.7, ctx.currentTime);
    this.ticks = new Deck([0, 1, 2, 3, 4, 5, 6, 7, 8], random); this.thuds = new Deck([9, 10, 11], random);
    this.due = ctx.currentTime + 14 + 30 * random();
  }

  /** The air in the ducts carries it round corners. */
  protected override heard(air: Air) { const h = super.heard(air); return air.home ? { ...h, loud: h.loud * (1 + 0.6 * air.home.apart * air.home.within) } : h; }

  private blow(on: boolean, now: number): void { this.fanned.much.set(on ? 1 : 0, now); this.fanned.rate.set(on ? 1 : 0.7, now); }

  protected run({ now, up }: Air): void {
    const { random } = this;
    if (up <= 0) { if (this.state !== 'cold') this.blow(false, now); this.state = 'cold'; this.due = now + 20 + 25 * random(); return; }
    if (now >= this.due) {
      if (this.state === 'cold') {
        this.state = 'lit'; this.due = now + 7 + 3 * random();
        this.cut1(this.shelf, 'power', this.shelf.cuts('power').findIndex((c) => c.what === 'relay'), now + 0.05, 0.2, 1.5);
        // The burner takes: a breath of flame in a tin box.
        this.cut1(this.shelf, 'duct', this.thuds.draw(), now + 1.6, 0.9, 0.52);
        this.settles = now + 40;
      } else if (this.state === 'lit') { this.state = 'blowing'; this.due = now + 65 + 60 * random(); this.blow(true, now); this.tick = now + 2; this.settles = now + 34; }
      else { this.state = 'cold'; this.due = now + 80 + 110 * random(); this.blow(false, now); this.tick = now + 3; this.settles = now + 55; }
    }
    if (now < this.tick) return;
    const left = clamp((this.settles - now) / 45);
    if (left <= 0) { this.tick = Infinity; return; }
    const thud = random() < 0.09;
    this.cut1(this.shelf, 'duct', (thud ? this.thuds : this.ticks).draw(), now + 0.02, (thud ? 1.2 : 0.75) * (0.25 + 0.75 * random()) * (0.4 + 0.6 * left), 0.8 + 0.35 * random());
    this.tick = now + (0.35 + 3.2 * random() ** 2) / (0.3 + left);
  }

  override stop(): void { this.fan.stop(); this.fan.disconnect(); this.much.disconnect(); super.stop(); }
}

/**
 * The television in the living room, still plugged into the camcorder. Nobody talks on it. It gives back what the camcorder's microphone hears, out of a loudspeaker the size of a saucer:
 * one's own steps on the carpet, one's own breath, and under them the tape going round.
 */
export class Feed extends Indoors {
  private drum: AudioBufferSourceNode;
  private low: GainNode;
  private ear: GainNode;
  private tin: BiquadFilterNode;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, private mike: AudioNode, random: () => number) {
    super(ctx, out, source, 13);
    this.base = -30; this.close = -9; this.wall = [290, 800, 1300, 2400]; this.rise = 0.4;
    this.drum = loop(ctx, shelf, 'drum', 1, random());
    this.low = ctx.createGain(); this.low.gain.value = db(-15);
    this.ear = ctx.createGain(); this.ear.gain.value = db(-1);
    this.tin = ctx.createBiquadFilter(); this.tin.type = 'bandpass'; this.tin.frequency.value = 1100; this.tin.Q.value = 0.55;
    this.drum.connect(this.low).connect(this.tin); mike.connect(this.ear).connect(this.tin);
    this.tin.connect(this.input);
  }

  protected run(): void { /* as long as it is on */ }
  override stop(): void { this.drum.stop(); this.mike.disconnect(this.ear); for (const n of [this.drum, this.low, this.ear, this.tin]) n.disconnect(); super.stop(); }
}

/** The strings on the tree. Every filament sings with the mains, far too softly to hear, but there are two hundred of them. */
export class Strings extends Indoors {
  private wire: OscillatorNode;

  constructor(ctx: BaseAudioContext, out: AudioNode, source: Source) {
    super(ctx, out, source, 6);
    this.base = -66; this.close = -52; this.wall = [300, 300, 900, 900];
    this.wire = ctx.createOscillator();
    const partials = Float32Array.from({ length: 40 }, (_, n) => (n === 0 ? 0 : (n % 2 ? 1 : 0.55) * n ** -0.7 * (n % 3 ? 1 : -1)));
    this.wire.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(partials.length), partials));
    this.wire.frequency.value = 120;
    this.wire.connect(this.input);
    this.wire.start();
  }

  protected run(): void { /* as long as there is power */ }
  override stop(): void { this.wire.stop(); this.wire.disconnect(); super.stop(); }
}

/** The night feeling its way in past the open door. */
export class Draft extends Indoors {
  private wind: AudioBufferSourceNode;
  private much: GainNode;
  private dial: Dial;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, out, source, 8);
    this.base = -60; this.close = -12; this.mains = false;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.wind = loop(ctx, shelf, 'draft', 0.86, random());
    this.wind.connect(this.much).connect(this.input);
    this.dial = new Dial(this.much.gain, 0.7);
  }

  /** From the step one stands in the wind itself. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * (air.home?.within ?? 0) }; }
  protected run({ now, gust }: Air): void { this.dial.set(clamp((gust - 0.35) / 1.1, 0.06, 1) ** 1.5, now); }
  override stop(): void { this.wind.stop(); this.wind.disconnect(); this.much.disconnect(); super.stop(); }
}

/** The lines the inner walls lie on, in the house's own axes: right of the living room, left of it, and between front and back. */
const RIGHT = 1, LEFT = -4.45, MIDDLE = 4.35;
/** Which side of a wall something is on, with a step's width of doorway between. */
const side = (at: number, wall: number) => smooth(wall - 0.5, wall + 0.5, at);

/**
 * The walls of the house one can walk into. Whatever is out there comes in dulled through them, and clearer by the open front door; what sounds in here gets the short, soft answer of rooms
 * full of carpet and curtains. In the cold the frame lets go of itself with a crack every so often.
 */
export class Home {
  /** Everything that stands in the house goes here. */
  readonly input: GainNode;
  /** 0 outside to 1 inside. */
  within = 0;
  readonly at: Threshold = { within: 0, ajar: 0, apart: 0 };
  private nodes: AudioNode[] = [];
  private dials: Record<'open' | 'walls' | 'door' | 'tone' | 'pan' | 'room' | 'boots', Dial>;
  private room: { send: GainNode; boots: GainNode; answer: ConvolverNode };
  private answering = false;
  /** What lets the world in: only there while one is inside, since all of it costs something. */
  private ways: AudioNode[];
  private creaks: Deck<number>;
  private crack: number;
  private here: [number, number] = [0, 0];

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, readonly near: AudioNode, private world: AudioNode, private lot: Lot | undefined, private tile: readonly [number, number], private random: () => number) {
    const keep = <T extends AudioNode>(n: T): T => { this.nodes.push(n); return n; }, gain = (v = 0) => { const g = keep(ctx.createGain()); g.gain.value = v; return g; };
    const lowpass = (f: number, q = 0.4) => { const l = keep(ctx.createBiquadFilter()); l.type = 'lowpass'; l.frequency.value = f; l.Q.value = q; return l; };
    this.input = gain(1);
    this.input.connect(out);
    const open = gain(1), walls = gain(), door = gain(), tone = lowpass(3000), pan = keep(ctx.createStereoPanner());
    world.connect(open).connect(out);
    const brick = lowpass(330);
    brick.connect(walls).connect(out);
    // A doorway is one place, not a sky all round.
    door.channelCount = 1; door.channelCountMode = 'explicit';
    door.connect(tone).connect(pan).connect(out);
    this.ways = [brick, door];
    const send = gain(), boots = gain(), answer = keep(ctx.createConvolver());
    answer.buffer = this.carpeted();
    this.input.connect(send); near.connect(boots);
    send.connect(answer); boots.connect(answer);
    this.room = { send, boots, answer };
    this.dials = { open: new Dial(open.gain, 0.12), walls: new Dial(walls.gain, 0.12), door: new Dial(door.gain, 0.15), tone: new Dial(tone.frequency, 0.15, true), pan: new Dial(pan.pan, 0.1), room: new Dial(send.gain, 0.1), boots: new Dial(boots.gain, 0.1) };
    this.dials.open.set(1, ctx.currentTime);
    for (const k of ['walls', 'door', 'room', 'boots'] as const) this.dials[k].set(0, ctx.currentTime);
    this.creaks = new Deck(shelf.cuts('creak').map((_, i) => i), random);
    this.crack = ctx.currentTime + 18;
  }

  /** The answer of a small furnished room: a few near walls, then a quarter of a second of nothing much, duller as it goes. */
  private carpeted(): AudioBuffer {
    const { ctx } = this, grain = grains(11), n = Math.round(ctx.sampleRate * 0.3), b = ctx.createBuffer(2, n, ctx.sampleRate);
    for (let ear = 0; ear < 2; ear++) {
      const x = b.getChannelData(ear);
      let dull = 0;
      for (let i = 0; i < n; i++) {
        const t = i / ctx.sampleRate, open = 0.5 * Math.exp(-t / 0.06) + 0.05;
        dull += open * (grain() * Math.exp(-t / 0.052) * smooth(0.003, 0.012, t) - dull);
        x[i] = dull * (1 - i / n);
      }
      for (const [at, loud] of [[0.0052, 0.5], [0.0081, -0.36], [0.0127, 0.3], [0.0189, 0.2]]) x[Math.round((at + ear * 0.0009) * ctx.sampleRate)] += loud * (1 + 0.2 * grain());
    }
    return b;
  }

  /** How many inner walls lie between these ears and something in the house. */
  between(s: Source): number {
    if (!this.lot) return 0;
    const [right, back] = into(this.lot, round(s.x - this.lot.x, this.tile[0]), round(s.z - this.lot.z, this.tile[1])), [r, b] = this.here;
    return Math.abs(side(r, RIGHT) - side(right, RIGHT)) + Math.abs(side(r, LEFT) - side(right, LEFT)) + Math.abs(side(b, MIDDLE) - side(back, MIDDLE));
  }

  update(who: Listener, now: number): void {
    const { dials, at, random, lot } = this, w = clamp(this.within);
    at.within = w;
    // From where to where the door is: it stands at the middle of the front.
    let off = 3, across = 0;
    if (lot) {
      const dx = round(lot.x - who.x, this.tile[0]), dz = round(lot.z - who.z, this.tile[1]);
      this.here = into(lot, -dx, -dz);
      off = Math.hypot(dx, dz); across = (dx * Math.cos(who.yaw) - dz * Math.sin(who.yaw)) / Math.max(off, 0.4);
      at.ajar = this.here[1] < 0.5 ? smooth(8, 0.8, off) * (0.5 + 0.5 * smooth(-0.2, 0.7, -this.here[1] / Math.max(off, 0.3))) : 0;
    }
    const past = lot ? Math.abs(side(this.here[0], RIGHT)) + Math.abs(side(this.here[0], LEFT) - 1) + side(this.here[1], MIDDLE) : 0;
    dials.open.set((1 - w) ** 1.5, now);
    dials.walls.set(db(-7) * w, now);
    dials.door.set(w * db(-4 - 14 * Math.log10(Math.max(off, 0.6) / 0.6) - 4 * past), now);
    dials.tone.set((900 + 8000 * smooth(5, 0.4, off)) * 0.5 ** past, now);
    dials.pan.set(clamp(across * 0.7 * smooth(0.3, 1.8, off), -0.7, 0.7), now);
    dials.room.set(w * db(-11), now); dials.boots.set(w * db(-8), now);
    if (w > 0 !== this.answering) {
      this.answering = w > 0;
      if (this.answering) { this.room.answer.connect(this.out); for (const way of this.ways) this.world.connect(way); } else { this.room.answer.disconnect(); for (const way of this.ways) this.world.disconnect(way); }
    }
    if (now < this.crack) return;
    this.crack = now + 22 + 50 * random();
    if (w > 0.5 && this.shelf.has('creak')) this.let(now);
  }

  /** A nail or a beam, somewhere over the ceiling. */
  private let(now: number): void {
    const { ctx, shelf, random } = this, cut = shelf.cuts('creak')[this.creaks.draw()], source = shelf.source(ctx, 'creak'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), rate = 0.55 + 0.35 * random();
    source.playbackRate.value = rate; dull.type = 'lowpass'; dull.frequency.value = 500 + 900 * random(); dull.Q.value = 0.4; gain.gain.value = db(-15 - 9 * random()); pan.pan.value = 1.3 * (random() - 0.5);
    source.connect(dull).connect(gain).connect(pan).connect(this.input);
    release(source, dull, gain, pan);
    source.start(now + 0.03, cut.at, cut.for);
  }

  stop(): void { for (const n of this.nodes) n.disconnect(); }
}
