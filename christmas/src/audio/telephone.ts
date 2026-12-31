import { type Air, Place, type Source, fall } from './place';
import { Dial, type Shelf, clamp, db, release, smooth } from './shelf';

/** Seconds from one ring to the next, and how long the clapper goes in each: the telephone company's own measure. How often it rings before whoever it is gives up. */
const ROUND = 6, RINGS = 2, OFTEN = 8;
/** Seconds it rests after that before it is tried again, a little longer each time: whoever it is does not give up before midnight. */
const RESTS = 24, LONGER = 14;
/** Metres: from here one lifts the receiver; nearer than this it would begin in one's ear; and past this nobody hears it. */
const REACHED = 1.15, STARTS = 12, CARRIES = 150;
/** Seconds of nothing at all before the first ring, once the sky is quiet again; the longest it waits for somebody to be where one can hear it; and how long the dark goes on when it is over. */
const HUSH = 5, PATIENCE = 30, AFTER = 4;

/** The plate of the receiver, as large as a coin: for whoever stands there, and a few steps off it is a whisper. */
class Earpiece extends Place {
  constructor(ctx: BaseAudioContext, out: AudioNode, source: Source) { super(ctx, out, source, 9); this.mains = false; this.speaks(); }
  get plate(): AudioNode { return this.input; }
  protected heard({ at }: Air) { return { loud: db(-3 + fall(at.d, 0.8, 24)), near: 4200, far: 9000 }; }
  protected run(): void { /* it says what it is given */ }
}

/**
 * The street has no power, but a telephone line brings its own. When the dog has had its say and what flew over is gone, and one thinks that was all, the payphone in the park begins to ring: two seconds, and four of
 * snow. It goes on while one looks for it, also when there is light again. When one stands right before it it breaks off in the middle, the gong runs out, and somebody is on the line (tools/audio/booth.py).
 */
export class Caller extends Place {
  private state: 'nobody' | 'waits' | 'rings' | 'talks' | 'over' = 'nobody';
  /** How often it has been tried; and whether somebody was there, once and for all. */
  private tries = 0;
  private answered = false;
  private ear: Earpiece | null = null;
  private said: AudioBufferSourceNode[] = [];
  /** Since when nothing else has been heard; until when it waits, or when it was over. */
  private since = 0;
  private until = 0;
  private next = 0;
  private rung = 0;
  private bell: { source: AudioBufferSourceNode; much: GainNode; from: number } | null = null;
  private late: GainNode;
  private aside: StereoPannerNode;
  private woods: { loud: Dial; side: Dial };

  /** `clear`: where a voice goes. */
  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private clear: AudioNode = out) {
    super(ctx, out, source, CARRIES);
    this.mains = false;
    this.late = ctx.createGain(); this.aside = ctx.createStereoPanner();
    this.late.connect(this.aside).connect(out);
    this.woods = { loud: new Dial(this.late.gain, 0.3), side: new Dial(this.aside.pan, 0.3) };
  }

  /** Whether the street must stay dark for it. */
  get calling(): boolean { return this.state !== 'nobody' && !(this.state === 'rings' && this.tries > 0); }
  /** Whether the line is taken. */
  get busy(): boolean { return this.state !== 'nobody'; }

  /** The power has gone, and this time somebody will ring; if from here one would hear it. */
  expect(now: number, d: number): boolean {
    if (this.answered || this.busy || d > CARRIES * 0.8 || !this.shelf.has('bell')) return false;
    this.shelf.want(this.ctx, 'caller');
    this.state = 'waits'; this.tries = 0; this.since = now + 6; this.until = this.rung = 0;
    return true;
  }

  /** There is light again. Whoever has not rung yet leaves it at that; whoever rings goes on, since the line never was dark. */
  light(now: number): void { if (this.state === 'waits') this.over(now); }
  /** Nobody rings any more: what is ringing rings to its end. */
  over(now: number): void { if (this.busy && this.state !== 'over' && this.state !== 'talks') { this.state = 'over'; this.until = now; } }

  /** Before the rest, each time: `busy` while something else is to be heard, `away` indoors or deep among trees. */
  listen(now: number, d: number, busy: boolean, away: boolean): void {
    if (this.state !== 'waits') return;
    if (busy) { this.since = Math.max(now, this.since); this.until = 0; return; }
    if (now < this.since + HUSH) return;
    this.until ||= now + PATIENCE;
    if (now > this.until) this.over(now); else if (d > STARTS && d < CARRIES * 0.85 && !away) { this.state = 'rings'; this.next = now; }
  }

  /** Snow takes the edge off it, and leaves the two notes. It carries further than it should, and is never loud: from five metres on it does not grow. */
  protected heard({ at, through }: Air) { return { loud: db(-13.5 + fall(at.d, 5, 5)) * (0.25 + 0.75 * through), near: 2100 + 4400 * smooth(55, 5, at.d), far: 3200 + 5400 * smooth(60, 8, at.d) }; }

  protected run(air: Air): void {
    const { now, at, through } = air;
    this.woods.side.set(clamp(-0.6 * at.right, -0.7, 0.7), now);
    if (this.state === 'over') { if (now > this.until + AFTER) this.state = 'nobody'; return; }
    if (this.state === 'talks') { this.ear?.update({ ...air, at: { ...at, d: Math.hypot(at.flat, 0.25) } }); if (now > this.until) { this.hangs(); this.over_(now); } return; }
    if (this.state !== 'rings') return;
    this.woods.loud.set(db(-21 + fall(at.d, 18, 5)) * (0.4 + 0.6 * through), now);
    if (at.flat < REACHED) { this.breaks(now); this.answer(now); return; }
    if (now < this.next) return;
    if (this.rung >= OFTEN) { this.rung = 1; this.next = now + RESTS + LONGER * this.tries++; return; }
    this.ring(now + 0.03);
    this.rung++; this.next = now + ROUND;
  }

  private ring(when: number): void {
    const { ctx, shelf } = this, cuts = shelf.cuts('bell'), all = cuts.filter((c) => c.what === 'ring'), cut = all[Math.floor(this.random() * all.length)], back = cuts.find((c) => c.what === 'late')!;
    const source = shelf.source(ctx, 'bell'), much = ctx.createGain(), woods = shelf.source(ctx, 'bell'), dull = ctx.createBiquadFilter();
    // The first one is hardly believed.
    much.gain.value = this.rung ? 1 : db(-4);
    source.connect(much).connect(this.input);
    release(source, much);
    source.start(when, cut.at, cut.for);
    this.bell = { source, much, from: when };
    dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = 1700;
    woods.connect(dull).connect(this.late);
    release(woods, dull);
    woods.start(when + 0.42, back.at, back.for);
  }

  /** Stopped between two strokes: the clapper stands, the gongs run out, and the woods a little after them. */
  private breaks(now: number): void {
    const { bell, ctx, shelf } = this;
    if (!bell || now > bell.from + RINGS - 0.1) return;
    const at = Math.max(now + 0.03, bell.from + 0.25), last = shelf.cuts('bell').find((c) => c.what === 'last')!, source = shelf.source(ctx, 'bell');
    bell.much.gain.setTargetAtTime(0, at, 0.012); bell.source.stop(at + 0.2);
    source.connect(this.input);
    release(source);
    source.start(at, last.at, last.for);
    this.woods.loud.jump(0, at + 0.4, 0.3);
  }

  private over_(now: number): void { this.state = 'over'; this.until = now; }

  /** The receiver is off its hook; and then there is a room at the other end. */
  private answer(now: number): void {
    const { ctx, shelf } = this;
    this.answered = true;
    if (!shelf.has('caller')) { this.over_(now); return; }
    this.state = 'talks'; this.ear = new Earpiece(ctx, this.clear, this.source);
    const [lift, line] = ['lift', 'line'].map((what) => shelf.cuts('caller').find((c) => c.what === what)!), at = now + 0.55;
    for (const [cut, when, loud, to] of [[lift, at, db(-4), this.input], [line, at + lift.for * 0.8, 1, this.ear.plate]] as const) {
      const node = shelf.source(ctx, 'caller'), gain = ctx.createGain();
      gain.gain.value = loud; node.connect(gain).connect(to); release(node, gain); node.start(when, cut.at, cut.for);
      this.said.push(node);
    }
    this.until = at + lift.for + line.for + 0.5;
  }
  private hangs(): void { this.ear?.stop(); this.ear = null; this.said = []; }

  override stop(): void { for (const n of this.said) n.stop(); this.hangs(); this.late.disconnect(); this.aside.disconnect(); super.stop(); }
}
