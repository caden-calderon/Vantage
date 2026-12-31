import { Indoors } from './indoors';
import type { Air, Source } from './place';
import { Receiver } from './things';
import { type Row, type Shelf, db, release } from './shelf';

/** The tune (tools/audio/tune.py): beats a minute and beats from its beginning to its beginning. */
const BPM = 138, BEATS = 384, LONG = (BEATS * 60) / BPM;
/** The bar in which it is when one first hears it: the last time round but one, when everybody is on the floor. */
const BEGINS = 56;
/** What stands under each half bar of a time round, semitones over C, for the string that dies away when they have gone. */
const ROOTS = [...'0099227700550927009922770055270055660099225502770099227700552707'].map(Number);
/** How little may lie between somebody and the players, in walls, before they are gone: half a metre before the doorway. */
const NEAR = 0.32;

/**
 * Where the party is. It never stops playing, and it is never where one is: as one comes in, whoever was there has just gone, and it goes on next door in the same bar.
 * A record in the living room, four people with instruments in the garage: one tune, the same clock.
 */
export class Next {
  where: 'disc' | 'band' = 'disc';
  /** When it began, on the sound's own clock. */
  readonly began: number;
  constructor(now: number) { this.began = now - (BEGINS * 4 * 60) / BPM; }

  /** Seconds into the tune. */
  at(now: number): number { return (((now - this.began) % LONG) + LONG) % LONG; }
  beat(now: number): number { return (this.at(now) * BPM) / 60; }
  /** The next eighth from now, swung as they swing: nobody stops in the middle of a note. */
  stroke(now: number): number { const b = this.beat(now), whole = Math.floor(b), part = b - whole, to = part < 0.62 ? whole + 0.64 : whole + 1; return now + ((to - b) * 60) / BPM; }
}

/** One of the two places the tune comes from. */
export class Tune extends Indoors {
  private play: AudioBufferSourceNode | null = null;
  private gate: GainNode;
  private open: boolean | null = null;
  private times = 0;
  /** When it has fallen silent. */
  private shut = 0;
  /** What stays behind in the room, once they have gone. */
  private left: { node: AudioBufferSourceNode; gain: GainNode } | null = null;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private which: 'disc' | 'band', private next: Next) {
    super(ctx, out, source, which === 'disc' ? 40 : 30);
    // The beat comes through the walls long before the tune does.
    if (which === 'disc') { this.base = -13; this.by = 19; this.close = -8; this.thins = 8; this.wall = [170, 640, 950, 2300]; this.ends = 0.35; }
    else { this.base = -13; this.by = 19; this.close = -6; this.thins = 5; this.wall = [130, 420, 700, 1500]; }
    this.gate = ctx.createGain(); this.gate.gain.value = 0; this.gate.connect(this.input);
  }

  /** A tune comes through a wall better than a voice does: its lower half hardly notices. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * db(1.8 * (air.home && air.home.within > 0.5 ? air.home.apart : 0) - 5 * Receiver.ear) }; }

  private get row(): Row { return this.which; }

  private begin(now: number): void {
    const { ctx, shelf, next } = this, cut = shelf.cuts(this.row)[0], margin = (cut.for - LONG) / 2, node = shelf.source(ctx, this.row), at = now + 0.05;
    node.loop = true; node.loopStart = cut.at + margin; node.loopEnd = node.loopStart + LONG;
    node.connect(this.gate); node.start(at, node.loopStart + next.at(at));
    this.play = node;
  }

  private end(): void { if (!this.play) return; this.play.stop(); this.play.disconnect(); this.play = null; }

  protected run({ now, up, home }: Air): void {
    const { next, which } = this, inside = !!home && home.within > 0.4 && home.apart < NEAR;
    // After the dark they are where they would have been.
    if (up < 0.05) { if (this.play && this.volts < 0.05) { const p = this.play; this.play = null; p.playbackRate.setTargetAtTime(0.3, now, 0.35); p.stop(now + 1.5); release(p); this.open = null; } return; }
    if (inside && next.where === which) { next.where = which === 'disc' ? 'band' : 'disc'; this.gone(now); }
    const open = next.where === which;
    // Whoever is not heard need not play: the tune knows where it is without them.
    if (open && !this.play) this.begin(now); else if (!open && this.play && now > this.shut) this.end();
    if (open !== this.open) {
      const at = this.open === null ? now : next.stroke(now + 0.02), g = this.gate.gain;
      g.cancelScheduledValues(now); g.setValueAtTime(g.value, now); g.setTargetAtTime(open ? 1 : 0, at, open ? 0.3 : 0.02);
      this.open = open; this.shut = at + 0.3;
      if (open) this.leave1(now);
    }
  }

  /** They have just gone. The brass still sings, a string dies on the chord they were at, and the amplifier hums to nobody; or the needle runs on in the last groove. */
  private gone(now: number): void {
    const { ctx, shelf, next } = this, at = next.stroke(now + 0.02);
    // Whoever was here has put something down and pushed something back on the way out: a glass, a chair.
    if (shelf.has('guests')) {
      const all = shelf.cuts('guests'), which = (what: string) => all.findIndex((c) => c.what === what);
      this.cut1(shelf, 'guests', which('glass') + (this.times % 3), at + 0.3, db(this.which === 'disc' ? -3 : -6), 0.96);
      if (this.times++ % 2 === 0) this.cut1(shelf, 'guests', which('chair'), at + 0.75, db(-3), 0.92);
    }
    if (this.which === 'disc') {
      if (!shelf.has('runout')) return;
      const node = shelf.source(ctx, 'runout'), cut = shelf.cuts('runout')[0], gain = ctx.createGain();
      node.loop = true; node.loopStart = cut.at + 0.08; node.loopEnd = cut.at + cut.for - 0.08; node.playbackRate.value = 0.96;
      gain.gain.setValueAtTime(0, now); gain.gain.setTargetAtTime(db(-1), at + 0.1, 0.05);
      node.connect(gain).connect(this.input); node.start(now, node.loopStart);
      this.left = { node, gain };
      return;
    }
    if (!shelf.has('tails')) return;
    const cuts = shelf.cuts('tails'), root = ROOTS[Math.floor(next.beat(at) / 2) % ROOTS.length];
    const ring = (what: string, rate: number, loud: number) => {
      const i = cuts.findIndex((c) => c.what === what); if (i < 0) return;
      const node = shelf.source(ctx, 'tails'), gain = ctx.createGain(); node.playbackRate.value = rate; gain.gain.value = loud;
      node.connect(gain).connect(this.input); release(node, gain); node.start(at, cuts[i].at, cuts[i].for);
    };
    ring('cymbal', 1, db(-5)); ring('string', 2 ** ((root > 6 ? root - 12 : root) / 12), db(-9));
  }

  /** The needle has been lifted again. */
  private leave1(now: number): void { const l = this.left; if (!l) return; l.gain.gain.setTargetAtTime(0, now, 0.04); l.node.stop(now + 0.4); release(l.node, l.gain); this.left = null; }

  override cut(now: number): void { super.cut(now); this.open = null; this.leave1(now); }
  override stop(): void { this.end(); this.left?.node.stop(); this.left?.node.disconnect(); this.left?.gain.disconnect(); this.gate.disconnect(); super.stop(); }
}

