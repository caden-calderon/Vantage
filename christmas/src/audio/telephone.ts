import { type Air, Place, type Source, fall } from './place';
import { Dial, type Shelf, clamp, db, release, smooth } from './shelf';

/** Seconds from one ring to the next, and how long the clapper goes in each: the telephone company's own measure. How often it rings before whoever it is gives up. */
const ROUND = 6, RINGS = 2, OFTEN = 8;
/** Metres: from here one might lift the receiver; nearer than this it would begin in one's ear; and past this nobody hears it. */
const REACHED = 4, STARTS = 12, CARRIES = 150;
/** Seconds of nothing at all before the first ring, once the sky is quiet again; the longest it waits for somebody to be where one can hear it; and how long the dark goes on when it is over. */
const HUSH = 5, PATIENCE = 30, AFTER = 4;

/**
 * The street has no power, but a telephone line brings its own. When the dog has had its say and what flew over is gone, and one thinks that was all, the payphone in the park begins to ring: two seconds, and four of
 * snow. It goes on while one looks for it. When one has nearly got there it breaks off in the middle, and only the gong runs out.
 */
export class Caller extends Place {
  private state: 'nobody' | 'waits' | 'rings' | 'over' = 'nobody';
  /** Since when nothing else has been heard; until when it waits, or when it was over. */
  private since = 0;
  private until = 0;
  private next = 0;
  private rung = 0;
  private bell: { source: AudioBufferSourceNode; much: GainNode; from: number } | null = null;
  private late: GainNode;
  private aside: StereoPannerNode;
  private woods: { loud: Dial; side: Dial };

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, CARRIES);
    this.mains = false;
    this.late = ctx.createGain(); this.aside = ctx.createStereoPanner();
    this.late.connect(this.aside).connect(out);
    this.woods = { loud: new Dial(this.late.gain, 0.3), side: new Dial(this.aside.pan, 0.3) };
  }

  /** Whether the street must stay dark for it. */
  get calling(): boolean { return this.state !== 'nobody'; }

  /** The power has gone, and this time somebody will ring; if from here one would hear it. */
  expect(now: number, d: number): boolean {
    if (d > CARRIES * 0.8 || !this.shelf.has('bell')) return false;
    this.state = 'waits'; this.since = now + 6; this.until = this.rung = 0;
    return true;
  }

  /** Somebody has light again, or nobody rings any more: what is ringing rings to its end. */
  over(now: number): void { if (this.calling && this.state !== 'over') { this.state = 'over'; this.until = now; } }

  /** Before the rest, each time: `busy` while something else is to be heard, `away` indoors or deep among trees. */
  listen(now: number, d: number, busy: boolean, away: boolean): void {
    if (this.state !== 'waits') return;
    if (busy) { this.since = Math.max(now, this.since); this.until = 0; return; }
    if (now < this.since + HUSH) return;
    this.until ||= now + PATIENCE;
    if (now > this.until) this.over(now); else if (d > STARTS && d < CARRIES * 0.85 && !away) { this.state = 'rings'; this.next = now; }
  }

  /** Snow takes the edge off it, and leaves the two notes. It carries further than it should, and is never loud: near it one would only want it to stop. */
  protected heard({ at, through }: Air) { return { loud: db(-13.5 + fall(at.d, 5, 5)) * (0.25 + 0.75 * through), near: 2100 + 4400 * smooth(55, 5, at.d), far: 3200 + 5400 * smooth(60, 8, at.d) }; }

  protected run({ now, at, through }: Air): void {
    this.woods.side.set(clamp(-0.6 * at.right, -0.7, 0.7), now);
    if (this.state === 'over') { if (now > this.until + AFTER) this.state = 'nobody'; return; }
    if (this.state !== 'rings') return;
    this.woods.loud.set(db(-21 + fall(at.d, 18, 5)) * (0.4 + 0.6 * through), now);
    if (at.d < REACHED) { this.breaks(now); this.over(now); return; }
    if (now < this.next) return;
    if (this.rung >= OFTEN) { this.over(now); return; }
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

  override stop(): void { this.late.disconnect(); this.aside.disconnect(); super.stop(); }
}
