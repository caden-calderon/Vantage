import { loop } from './outdoors';
import { Deck, Dial, type Shelf, clamp, db, grains, release } from './shelf';

/** How loud its drum turns, decibels, before the microphone's automatic level lifts it: heard when one stands still in a quiet room and listens, gone under the snow. It was 9 dB more once and wore
 * the ear out; the notes it sings are held down in the recording itself (WHINE in tools/audio/cut.py), since the television in the living room gives them back as well. */
const DRUM = -37;

/**
 * The camcorder in the hand, to the ear: what its small microphone and its tape make of everything, and its own works, which sit two centimetres behind that microphone.
 * The microphone hears nearly the same with both its ears, little below a hundred and fifty hertz and nothing above ten thousand; an automatic level leans on whatever is loud and lets go
 * again slowly; the tape hisses and never runs quite evenly. With one's own eyes nothing of it is in the way.
 */
export class Camcorder {
  /** Everything heard goes in here. */
  readonly input: GainNode;
  /** And voices here: turning towards one has to tell, so the microphone's two ears are not brought together for them. */
  readonly clear: GainNode;
  /** Its own works. */
  private own: AudioNode;
  private take: GainNode;
  private spoken: GainNode;
  private bare: Dial;
  private taped: Dial;
  private nodes: AudioNode[] = [];
  private on = false;
  private joined = false;
  private leaves = 0;
  /** What turns only while it is held. */
  private turning: { drum: AudioBufferSourceNode; hiss: AudioBufferSourceNode; motors: AudioBufferSourceNode[]; wow: OscillatorNode[]; much: GainNode[] } | null = null;
  private dials: { drum: Dial; speed: Dial; motors: Dial[]; rates: Dial[] } | null = null;
  private works: GainNode;
  private tape: { late: DelayNode; hiss: GainNode; noise: AudioBuffer };
  private decks: Record<'start' | 'stop' | 'tick' | 'hunt' | 'grip', Deck<number>>;
  private way = 0;
  private still = 0;
  private ended = 0;
  private nextTick = 0;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, private random: () => number) {
    const keep = <T extends AudioNode>(n: T): T => { this.nodes.push(n); return n; }, gain = (v: number) => { const g = keep(ctx.createGain()); g.gain.value = v; return g; };
    const filter = (type: BiquadFilterType, f: number, q: number, much = 0) => { const b = keep(ctx.createBiquadFilter()); b.type = type; b.frequency.value = f; b.Q.value = q; b.gain.value = much; return b; };
    this.input = gain(1); this.clear = gain(1);
    const bare = gain(1), taped = gain(0);
    this.input.connect(bare).connect(out); this.clear.connect(bare);
    // Two ears a hand apart: half of what they hear they hear together.
    this.take = gain(1);
    const wide = gain(0.52), both = gain(0.48), thin = filter('highpass', 135, 0.6), box = filter('peaking', 1150, 0.7, 2.5), late = keep(ctx.createDelay(0.05));
    both.channelCount = 1; both.channelCountMode = 'explicit';
    this.take.connect(wide).connect(thin); this.take.connect(both).connect(thin);
    late.delayTime.value = 0.006;
    const level = keep(ctx.createDynamicsCompressor());
    level.threshold.value = -40; level.knee.value = 16; level.ratio.value = 2.4; level.attack.value = 0.035; level.release.value = 0.95;
    this.spoken = gain(1); this.spoken.connect(thin);
    thin.connect(box).connect(level);
    this.works = gain(1); this.own = filter('highpass', 190, 0.6);
    this.own.connect(filter('peaking', 820, 0.8, 4)).connect(filter('lowpass', 7200, 0.5)).connect(this.works).connect(level);
    const hiss = gain(db(-61));
    // Past ten thousand there is nothing on the tape, its own hiss included.
    const top = filter('lowpass', 9800, 0.55);
    level.connect(gain(db(-9.5))).connect(late).connect(top).connect(filter('lowpass', 10200, 1.2)).connect(taped).connect(out);
    hiss.connect(filter('highshelf', 3500, 0.7, 5)).connect(top);
    this.tape = { late, hiss, noise: this.hissing() };
    this.bare = new Dial(bare.gain, 0.07); this.taped = new Dial(taped.gain, 0.07);
    this.bare.set(1, ctx.currentTime); this.taped.set(0, ctx.currentTime);
    const deck = (row: 'gear' | 'focus' | 'handle', what: string) => new Deck(shelf.cuts(row).flatMap((c, i) => (c.what === what ? [i] : [])), random);
    this.decks = { start: deck('gear', 'start'), stop: deck('gear', 'stop'), tick: deck('focus', 'tick'), hunt: deck('focus', 'hunt'), grip: deck('handle', 'grip') };
  }

  private hissing(): AudioBuffer {
    const { ctx } = this, grain = grains(7), n = ctx.sampleRate * 3, b = ctx.createBuffer(1, n, ctx.sampleRate), x = b.getChannelData(0);
    for (let i = 0; i < n; i++) x[i] = grain();
    return b;
  }

  private play(row: 'gear' | 'focus' | 'handle', index: number, when: number, loud: number, rate: number): void {
    const cut = this.shelf.cuts(row)[index], source = this.shelf.source(this.ctx, row), gain = this.ctx.createGain();
    source.playbackRate.value = rate; gain.gain.value = loud;
    source.connect(gain).connect(this.own);
    release(source, gain);
    source.start(when, cut.at, cut.for);
  }
  private find(what: string): number { return this.shelf.cuts('gear').findIndex((c) => c.what === what); }

  /** Taken up or put down; `quiet` when it had been in the hand all along. */
  hold(on: boolean, quiet = false): void {
    if (on === this.on) return;
    const { ctx, random } = this, now = ctx.currentTime;
    this.on = on;
    // It may be put down again before it is quite up.
    this.bare.clear(now); this.taped.clear(now);
    if (on) {
      if (!this.joined) { this.input.connect(this.take); this.clear.connect(this.spoken); this.joined = true; }
      this.start(now, quiet);
      this.bare.jump(0, now, 0.07); this.taped.jump(1, now, 0.07);
      // The hand through the strap, the switch, the tape laid round the drum.
      if (!quiet) { this.play('handle', this.decks.grip.draw(), now + 0.02, 0.24, 0.95 + 0.1 * random()); this.play('handle', 0, now + 0.17, 0.44, 0.97 + 0.05 * random()); }
      this.leaves = Infinity;
      return;
    }
    if (!quiet) this.play('handle', 1, now + 0.01, 0.4, 0.92 + 0.06 * random());
    this.dials?.drum.clear(now); this.dials?.speed.clear(now);
    this.dials?.drum.jump(0, now, 0.16); this.dials?.speed.jump(0.5, now, 0.25);
    for (const m of this.dials?.motors ?? []) m.jump(0, now, 0.03);
    // The clunk is still the microphone's to hear.
    this.bare.jump(1, now + (quiet ? 0 : 0.2), 0.09); this.taped.jump(0, now + (quiet ? 0 : 0.26), 0.1);
    this.leaves = now + 1.6; this.way = 0;
  }

  private start(now: number, quiet: boolean): void {
    if (this.turning) this.halt();
    const { ctx, shelf, random, tape } = this, gain = () => { const g = ctx.createGain(); g.gain.value = 0; g.connect(this.own); return g; };
    const drum = loop(ctx, shelf, 'drum', quiet ? 1 : 0.45, random()), motors = [0, 1].map((i) => loop(ctx, shelf, 'zoom', 1, random(), i)), much = [gain(), gain(), gain()];
    drum.connect(much[0]); motors.forEach((m, i) => m.connect(much[i + 1]));
    const hiss = ctx.createBufferSource();
    hiss.buffer = tape.noise; hiss.loop = true; hiss.connect(tape.hiss); hiss.start(now, random() * 2);
    // A slow lean and a quick shiver in the speed of the tape, a tenth of a percent each.
    const wow = ([[0.8, 0.00016], [6.7, 0.000022]] as const).map(([f, deep]) => { const o = ctx.createOscillator(), g = ctx.createGain(); o.frequency.value = f; g.gain.value = deep; o.connect(g).connect(tape.late.delayTime); o.start(now); much.push(g); return o; });
    this.turning = { drum, hiss, motors, wow, much };
    this.dials = { drum: new Dial(much[0].gain, 0.35), speed: new Dial(drum.playbackRate, 0.3), motors: [new Dial(much[1].gain, 0.028), new Dial(much[2].gain, 0.028)], rates: motors.map((m) => new Dial(m.playbackRate, 0.05)) };
    this.dials.drum.set(0, now); this.dials.speed.set(quiet ? 1 : 0.45, now);
    for (const d of this.dials.motors) d.set(0, now);
    for (const d of this.dials.rates) d.set(0.6, now);
    this.dials.drum.jump(db(DRUM), now + (quiet ? 0 : 0.75), 0.3); this.dials.speed.jump(1, now + (quiet ? 0 : 0.8), 0.22);
  }

  private halt(): void {
    const t = this.turning;
    if (!t) return;
    for (const s of [t.drum, t.hiss, ...t.motors, ...t.wow]) { s.stop(); s.disconnect(); }
    for (const g of t.much) g.disconnect();
    this.turning = this.dials = null;
  }

  /** Every frame: -1 to 1, how fast the lens is driven, outward positive. */
  zoom(speed: number): void {
    const { dials, random } = this, now = this.ctx.currentTime, v = Math.min(1, Math.abs(speed)) || 0;
    if (!dials || !this.on) return;
    const way = v < 0.03 ? 0 : speed > 0 ? 1 : -1;
    if (way !== this.way) {
      // A tooth takes up its slack as it starts, and lets it go as it stops; not again for every touch of the wheel.
      if (way && now - this.still > 0.09) this.play('gear', this.decks.start.draw(), now, db(-13), 0.95 + 0.1 * random());
      else if (!way && now - this.ended > 0.2) this.play('gear', this.decks.stop.draw(), now, db(-15), 0.95 + 0.1 * random());
      if (!way) this.still = now;
      this.way = way;
    }
    dials.motors[0].set(way > 0 ? db(-17) * v ** 0.45 : 0, now); dials.motors[1].set(way < 0 ? db(-18) * v ** 0.45 : 0, now);
    // Which way it is driven also tells in the note: it pushes harder outward.
    if (way) dials.rates[way > 0 ? 0 : 1].set(0.52 + 0.53 * v ** 0.8, now);
  }

  /** The lens has come to the end of its travel. */
  zoomEnd(which: -1 | 1): void {
    const now = this.ctx.currentTime;
    if (!this.on || now - this.ended < 0.35) return;
    this.ended = now;
    for (const m of this.dials?.motors ?? []) m.set(0, now);
    this.play('gear', this.find('end'), now, db(which > 0 ? -6 : -7.5), which > 0 ? 1 : 1.13);
    this.play('gear', this.decks.stop.draw(), now + 0.012, db(-15), 0.9);
  }

  /** Every frame: 0 to 1, how hard the lens is looking for something to rest on. */
  focus(amount: number): void {
    const now = this.ctx.currentTime, { random } = this, a = clamp(amount || 0);
    if (!this.on || a < 0.06 || now < this.nextTick) return;
    // A ring the size of a coin is stepped to and fro: single ticks while it is nearly right, a run of them when it has lost its way.
    const run = a > 0.45 && random() < 0.5 * a, i = (run ? this.decks.hunt : this.decks.tick).draw(), rate = 1.12 + 0.12 * random();
    this.play('focus', i, now, db(-27 + 7 * a - (run ? 2 : 0)), rate);
    this.nextTick = now + (run ? this.shelf.cuts('focus')[i].for / rate + 0.05 : 0.24 - 0.13 * a) * (0.85 + 0.3 * random());
  }

  /** Lets go of what is no longer heard. */
  update(now: number): void {
    if (now < this.leaves || this.on || !this.joined) return;
    this.halt();
    this.input.disconnect(this.take); this.clear.disconnect(this.spoken);
    this.joined = false;
  }

  stop(): void { this.halt(); for (const n of this.nodes) n.disconnect(); }
}
