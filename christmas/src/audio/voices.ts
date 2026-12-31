import { Indoors, Radio, TURNING } from './indoors';
import { loop } from './outdoors';
import type { Air, Source } from './place';
import { type Shelf, db, release } from './shelf';
import { type Done, called } from './things';
import { Tuner } from './tuner';

/** A voice finds its way round corners better than a tick does: one hears that somebody speaks long before one hears what. */
abstract class Voice extends Indoors {
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * db(air.home ? 1.2 * Math.min(air.home.apart, 3) * air.home.within : 0) }; }
}

/** The deed that sets the telephone going (tools/blue), seconds until it first rings, from ring to ring, and how much smaller a bell it has than the one in the park. */
const CALL = 'blue/call', SOON = 0.9, RING = 4.6, SMALLER = 1.19;
/** Which machines have had their call tonight. */
const ANSWERED = new WeakSet<Source>();

/**
 * His one modern thing, beside the telephone. Once in a visit it rings, twice; then a small tape says who lives here, in her voice, and for a while nobody says anything: snow on a line, a lamp that hums, a coin that falls
 * through. Whoever it was hangs up. Not while her piano can still be heard; and if the power goes in the middle of it, that was all.
 */
export class Answering extends Voice {
  private playing: AudioBufferSourceNode[] = [];

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private done: Done) {
    super(ctx, out, source, 34);
    this.speaks();
    // From the street it is a murmur at most.
    this.base = -34; this.close = -1.5; this.thins = 11; this.wall = [300, 700, 900, 1700]; this.rise = 0.03;
  }

  protected run({ now, up }: Air): void {
    if (up <= 0) { this.end(); return; }
    if (ANSWERED.has(this.source) || !this.done.has(CALL) || !this.shelf.has('bell') || !Tuner.rests(now)) return;
    ANSWERED.add(this.source);
    const { shelf } = this, bells = called(shelf, 'bell', 'ring'), say = (what: string, at: number, loud = 0): number => at + this.put('machine', called(shelf, 'machine', what)[0], at, db(loud), 1);
    let at = now + SOON;
    this.put('bell', bells[0], at, db(4), SMALLER); this.put('bell', bells[1], at + RING, db(4), SMALLER);
    // It takes the call in the pause after the second one.
    at = say('on', at + RING + 2.6);
    at = say('hello', at + 0.25);
    at = say('tone', at + 0.1);
    at = say('nobody', at + 0.12);
    Tuner.hush = say('off', at + 0.05);
  }

  private put(row: 'bell' | 'machine', index: number, at: number, loud: number, rate: number): number {
    const { ctx, shelf } = this, node = shelf.source(ctx, row), gain = ctx.createGain(), cut = shelf.cuts(row)[index];
    node.playbackRate.value = rate; gain.gain.value = loud;
    node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at, cut.for);
    this.playing.push(node);
    return cut.for / rate;
  }

  private end(): void { for (const n of this.playing) n.stop(); this.playing = []; }
  override cut(now: number): void { super.cut(now); for (const n of this.playing) n.stop(now + 0.3); if (this.playing.length) Tuner.hush = now; this.playing = []; }
  override stop(): void { this.end(); super.stop(); }
}

/** What he has to say, but for what he says when the lights are back; and what of it is for somebody. */
const FOR = ['ruth', 'nurse', 'piano', 'hill', 'teacher', 'supper', 'party'], SAYS = [...FOR, 'cupboard', 'snow', 'roads', 'record'];
/** Seconds: how long the end of a record goes on under his first words, how long he has to have been silent before he speaks up for somebody who comes in, and how long he sits there before a word and after it. */
const UNDER = 2.6, SILENT = 14, BEFORE = 1.4, AFTER = 1.1;
/** Decibels: his records against his voice, what the mast sends when nobody says anything, and the needle in the last groove, both against their recordings. */
const RECORD = -3, MAST = -17, GROOVE = 0;

/** The deed of standing before it (tools/couple). */
const LISTENS = 'couple/listen';
/** What he has not said yet tonight, which side comes next, whether he has fallen asleep, whether the power is gone and whether somebody has stood before him: the station goes on whether one is near enough or not. */
interface Night { left: string[]; side: number; asleep: boolean; dark: boolean; stood: boolean }
const NIGHTS = new WeakMap<Source, Night>();

/**
 * A man alone at a small station, on a small radio: a record, a few words, a record. He speaks up soon after somebody has come into the kitchen, and never says a thing twice. When he has said all of it the last record
 * runs out, and nobody lifts the needle. The set hangs on the house's own wires; when they are back he is awake again, and has been talking all the while.
 */
export class Nightradio extends Voice {
  private night: Night;
  private record: { node: AudioBufferSourceNode; gain: GainNode } | null = null;
  private voice: AudioBufferSourceNode | null = null;
  private mast: { node: AudioBufferSourceNode; gain: GainNode } | null = null;
  private now: 'nothing' | 'record' | 'word' | 'groove' = 'nothing';
  /** When what sounds now is over; and since when he has been silent. */
  private until = 0;
  private spoke = -Infinity;
  private inside = false;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private done: Done) {
    super(ctx, out, source, 18);
    this.speaks(); this.base = -31; this.close = -1.5; this.thins = 11; this.wall = [330, 700, 1100, 1900]; this.rise = 0.25;
    this.night = NIGHTS.get(source) ?? { left: this.drawn(), side: 0, asleep: false, dark: false, stood: false };
    NIGHTS.set(source, this.night);
  }

  /** The order of a night. It begins with one that is for somebody: more people run through a kitchen than sit down in it. */
  private drawn(): string[] {
    const first = FOR[Math.floor(this.random() * FOR.length)], rest = SAYS.filter((s) => s !== first), out = [first];
    while (rest.length) out.push(...rest.splice(Math.floor(this.random() * rest.length), 1));
    return out;
  }

  protected run({ now, up, home }: Air): void {
    const { night } = this;
    if (up <= 0) { if (!night.dark) { night.dark = true; this.end(); } return; }
    const inside = !!home && home.within > 0.4 && home.apart < 0.32, stands = this.done.has(LISTENS) && !night.stood, comes = inside && !this.inside || stands;
    this.inside = inside; night.stood ||= stands;
    this.air();
    // The set takes a moment, and so does he.
    if (night.dark) { night.dark = night.asleep = false; this.say('back', now + 1.6); return; }
    if (this.now === 'nothing') { if (night.asleep) this.groove(now); else this.play(now, 0.15 + 0.35 * this.random()); return; }
    if (comes && this.now === 'record' && night.left.length && now - this.spoke > SILENT && this.until - now > UNDER) {
      // Over the end of it, as they do.
      this.until = now + UNDER;
      this.fade(now, UNDER);
      this.say(night.left.shift()!, now + 0.55 * UNDER);
      return;
    }
    if (now < this.until) return;
    if (this.now === 'word') { this.spoke = now; this.play(now + AFTER, 0); }
    else if (this.now === 'record') { if (night.left.length) this.say(night.left.shift()!, now + BEFORE); else { night.asleep = true; this.groove(now); } }
  }

  private play(at: number, from: number): void {
    const { ctx, shelf, night } = this, sides = called(shelf, 'night', 'music'), cut = shelf.cuts('night')[sides[night.side++ % sides.length]], node = shelf.source(ctx, 'night'), gain = ctx.createGain(), skip = from * cut.for;
    gain.gain.setValueAtTime(from ? 0 : db(RECORD), at); if (from) gain.gain.linearRampToValueAtTime(db(RECORD), at + 0.3);
    node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at + skip, cut.for - skip);
    this.record = { node, gain }; this.now = 'record'; this.until = at + cut.for - skip;
  }

  private fade(now: number, seconds: number): void { const r = this.record; if (!r) return; r.gain.gain.setTargetAtTime(0, now, seconds / 3); r.node.stop(now + 2 * seconds); this.record = null; }

  private say(what: string, at: number): void {
    const { ctx, shelf } = this, cut = shelf.cuts('night')[called(shelf, 'night', what)[0]], node = shelf.source(ctx, 'night');
    node.connect(this.input); release(node); node.start(at, cut.at, cut.for);
    this.voice = node; this.now = 'word'; this.until = at + cut.for;
  }

  /** The needle at the innermost turn, and nobody there. */
  private groove(now: number): void {
    const { ctx, shelf } = this;
    this.now = 'groove'; this.until = Infinity;
    if (!shelf.has('runout')) { this.now = 'nothing'; return; }
    const cut = shelf.cuts('runout')[0], node = shelf.source(ctx, 'runout'), gain = ctx.createGain();
    node.loop = true; node.loopStart = cut.at + 0.08; node.loopEnd = cut.at + cut.for - 0.08; node.playbackRate.value = TURNING;
    gain.gain.setValueAtTime(0, now); gain.gain.linearRampToValueAtTime(db(GROOVE), now + 1.2);
    node.connect(gain).connect(this.input); node.start(now, node.loopStart);
    this.record = { node, gain };
  }

  /** The hush of the set itself, under all of it. */
  private air(): void {
    const { ctx, shelf } = this;
    if (this.mast || !shelf.has('static')) return;
    const cut = shelf.cuts('static')[0], node = shelf.source(ctx, 'static'), gain = ctx.createGain();
    node.loop = true; node.loopStart = cut.at + 0.08; node.loopEnd = cut.at + cut.for - 0.08; gain.gain.value = db(MAST);
    node.connect(gain).connect(this.input); node.start(0, node.loopStart);
    this.mast = { node, gain };
  }

  private end(): void {
    for (const n of [this.record?.node, this.voice, this.mast?.node]) { n?.stop(); n?.disconnect(); }
    this.record?.gain.disconnect(); this.mast?.gain.disconnect();
    this.record = this.voice = this.mast = null; this.now = 'nothing';
  }

  override stop(): void { this.end(); super.stop(); }
}

/** Metres on the floor from the telephone at which one is near enough to hear what the receiver says. */
const NEAR = 1.3;
const LISTENED = new WeakSet<Source>();

/**
 * Her receiver lies beside the telephone, so that she would hear if anybody spoke. Until somebody bends over it there is a hush in it, and far down another room's clock; then the telephone company says its piece, twice,
 * and howls to be heard across the room, and gives up. After that there is nothing in it at all. The line has batteries of its own, so in the dark it is the same.
 */
export class Offhook extends Indoors {
  private hush: AudioBufferSourceNode | null = null;
  private quiet: GainNode;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, out, source, 5.5);
    this.speaks(); this.mains = false; this.base = -80; this.close = -7; this.thins = 27; this.wall = [300, 300, 900, 900];
    this.quiet = ctx.createGain(); this.quiet.gain.value = db(-4); this.quiet.connect(this.input);
    if (!LISTENED.has(source) && shelf.has('line')) { this.hush = loop(ctx, shelf, 'line', 1, 0.4); this.hush.connect(this.quiet); }
  }

  protected run({ now, at, home }: Air): void {
    if (LISTENED.has(this.source) || !home || home.within < 0.5 || home.apart > 0.3 || at.flat > NEAR) return;
    LISTENED.add(this.source);
    const { shelf } = this, say = (what: string, when: number): number => when + this.cut1(shelf, 'offhook', called(shelf, 'offhook', what)[0], when, 1, 1);
    this.quiet.gain.setTargetAtTime(0, now + 0.3, 0.03); this.hush?.stop(now + 1);
    let when = say('said', now + 0.5);
    when = say('said', when + 0.7);
    say('howl', when + 0.5);
  }

  override stop(): void { this.hush?.stop(); this.hush?.disconnect(); this.quiet.disconnect(); super.stop(); }
}

/** The deed of coming in again from the garden (tools/engineer): by then the sixth clock is right, and a case stands in the passage. */
const HOME = 'engineer/home';
/** Decibels: his carols against what breaks into them, since somebody sleeps upstairs. */
const CAROLS = -5;
/** What has come in over his radio tonight. */
const HEARD = new WeakMap<Source, Set<string>>();

/**
 * The set on the signalman's bench plays old carols. Whoever comes into the workshop hears the railway's own wavelength break into them: a dispatcher, and a train on a branch that was torn up when he was young. It has one to
 * set down. And once whoever that was is in the house, one word more. Two calls in a night, and never the same.
 */
export class Benchradio extends Radio {
  private call: AudioBufferSourceNode | null = null;
  private until = 0;
  private heardIt: Set<string>;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, private done: Done) {
    super(ctx, shelf, out, source);
    this.speaks();
    this.heardIt = HEARD.get(source) ?? new Set();
    HEARD.set(source, this.heardIt);
    this.tune.gain.value = db(CAROLS);
  }

  protected override run(air: Air): void {
    super.run(air);
    const { now, up, home } = air, { heardIt, shelf, ctx } = this;
    if (up <= 0) { this.hangs(now); return; }
    if (now < this.until || !shelf.has('branch') || !home || home.within < 0.5 || home.apart > 0.32) return;
    const what = this.done.has(HOME) ? 'in' : 'down';
    if (heardIt.has(what)) return;
    heardIt.add(what);
    const node = shelf.source(ctx, 'branch'), gain = ctx.createGain(), cut = shelf.cuts('branch')[called(shelf, 'branch', what)[0]], at = now + 1.8;
    gain.gain.value = db(8);
    node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at, cut.for);
    this.call = node; this.until = at + cut.for;
    // A strong one close by pushes the far station aside, and lets it back.
    this.tune.gain.setTargetAtTime(db(-13), at - 0.02, 0.02); this.tune.gain.setTargetAtTime(db(CAROLS), this.until + 0.25, 0.3);
  }

  private hangs(now: number): void { if (!this.call) return; this.call.stop(); this.call = null; this.until = 0; this.tune.gain.cancelScheduledValues(now); this.tune.gain.setValueAtTime(db(CAROLS), now); }
  override cut(now: number): void { super.cut(now); this.call?.stop(now + 0.2); }
  override stop(): void { this.call?.stop(); super.stop(); }
}
