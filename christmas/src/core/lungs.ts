/** How a man breathes who walks, runs, stands in the cold and comes in to the warm: pure timing, no sound and no picture. The ear (audio/body.ts) and the fog (world/breath.ts) both follow it. */

/** Things that happen to a breath now and then. `relief`: the long one that is let go on coming in; `catch`: drawn in sharply, and kept. */
export type Rare = 'sniff' | 'cough' | 'shiver' | 'hands' | 'sigh' | 'relief' | 'catch';
/** One breath, settled as it begins. */
export interface Breathing {
  /** Which one, counted from the first. */
  k: number;
  /** Whether it goes in, and out, by the nose. */
  nosein: boolean; noseout: boolean;
  /** Seconds it is drawn in, let out, and rested after. */
  in: number; out: number; rest: number;
  /** 0 at ease to 1 spent, and how deep it is, 0 to 1. */
  need: number; depth: number;
  rare: Rare | null;
}
/** What the rest of the body says. */
export interface Work { effort: number; speed: number; running: boolean; /** Counted in steps, and steps a second. */ phase: number; cadence: number }

const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const smooth = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };

/** Seconds in which a long run wears one down, and in which that goes again. */
const WEARS = 55, MENDS = 70;
/** Seconds between two rare things at the least, and before one of a kind may come again. */
const APART = 24, AGAIN: Record<Rare, number> = { sniff: 75, cough: 170, shiver: 170, hands: 210, sigh: 120, relief: 100, catch: 0 };
/** Seconds he keeps his breath in when something startles him: less when he needs it. */
const KEEPS = 2.6;

export class Lungs {
  /** Share of each counted breath that is drawn in, however long that takes: what draws the fog knows only this. */
  static readonly INHALE = 0.4;
  /** Breaths so far, and the present one. */
  count = 0;
  now: Breathing;
  /** 0 to 1: what is left in the legs of a long run. */
  worn = 0;
  /** 0 out in the cold to 1 in a heated house. Whoever knows says so, every frame. */
  warm = 0;
  /** Another walk, another order of things. */
  seed = 1;

  private part = 0;
  private state: 'in' | 'kept' | 'out' | 'rest' = 'in';
  private since = 0;
  /** In step: at which step this breath began, and how many it takes. */
  private from = 0;
  private steps = 0;
  private keep = 0;
  private startled = false;
  private age = 0;
  private still = 0;
  private cold = 0;
  private inside = 0;
  /** Whether he has come in and not let it go yet. */
  private relieved = true;
  private mouth = 0;
  private last: { kind: Rare | null; at: number } = { kind: null, at: -APART };
  private lately = new Map<Rare, number>();
  private drawn = 0;

  constructor() { this.now = this.settle({ effort: 0, speed: 0, running: false, phase: 0, cadence: 0 }); }

  private chance(): number {
    let h = Math.imul(++this.drawn, 374761393) + Math.imul(this.seed, 668265263);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  /** The lights go out, or something is right there: he draws it in and stands with it. */
  startle(): void { this.startled = true; }

  update(dt: number, w: Work): void {
    this.age += dt;
    const wears = clamp((w.effort - 0.35) / 0.3);
    this.worn += (wears - this.worn) * (1 - Math.exp(-dt / (wears > this.worn ? WEARS : MENDS)));
    this.still = w.speed < 0.2 ? this.still + dt : 0;
    if (this.warm < 0.5) { this.cold += dt; if (this.cold > 25) this.relieved = false; this.inside = 0; } else { this.inside += dt; if (this.inside > 20) this.cold = 0; }
    this.since += dt;

    const { now } = this, I = Lungs.INHALE;
    let hurry = 1;
    // Whatever was still going out is gone first, quickly.
    if (this.startled) { if (this.state === 'in' && now.rare !== 'catch') { this.startled = false; this.keep = this.keeps(); } else if (this.state !== 'kept') hurry = 5; }
    const stride = this.steps && w.running && this.state !== 'kept' ? clamp((w.phase - this.from) / this.steps) : -1;
    if (this.steps && !w.running) this.steps = 0;
    if (this.state === 'in') {
      this.part = stride >= 0 ? Math.max(this.part, Math.min(I, stride * 2 * I)) : this.part + (I * dt) / now.in;
      if (this.part >= I - 1e-6) { this.part = I - 1e-6; this.state = this.keep > 0 ? 'kept' : 'out'; this.since = 0; if (this.state === 'out') this.part = I; }
    } else if (this.state === 'kept') {
      if (this.since > this.keep || (w.running && this.since > 0.8)) { this.keep = 0; this.steps = 0; this.state = 'out'; this.since = 0; this.part = I; this.startled = false; }
    } else {
      const whole = now.out + now.rest;
      this.part = stride >= 0 && hurry === 1 ? Math.max(this.part, I + (1 - I) * clamp((stride - 0.5) * 2)) : this.part + ((1 - I) * dt * hurry) / whole;
      if (this.part >= 1 - 1e-6) { this.count++; this.part = 0; this.state = 'in'; this.since = 0; this.now = this.settle(w); }
    }
  }

  private keeps(): number { return KEEPS * (1 - 0.75 * this.now.need) * (0.85 + 0.3 * this.chance()); }

  /** What the next one is like. */
  private settle(w: Work): Breathing {
    const need = clamp(0.72 * w.effort + 0.46 * this.worn + (w.running ? 0.1 : 0)), dice = () => this.chance();
    // The mouth opens when it must, and shuts again later than it would have had to open.
    this.mouth += (need - this.mouth) * (need > this.mouth ? 0.7 : 0.35);
    const nosein = this.mouth < 0.36 + 0.1 * dice(), noseout = nosein && this.mouth < 0.19 + 0.12 * dice(), own = dice();
    let whole = (1.4 + 3.5 * Math.exp(-3.2 * need)) * (0.88 + 0.24 * dice()), depth = smooth(0.42, 0.8, own + 0.7 * need + 0.1) * (0.55 + 0.45 * need) * (noseout ? 0.85 : 1);
    // By the mouth there is always something to see.
    if (!noseout) depth = Math.max(depth, 0.35 + 0.3 * need + 0.15 * own);
    this.steps = 0;
    if (w.running && !nosein && w.cadence > 0) {
      // In step: three to go in and three out, or two when he has less to spare.
      this.steps = need > 0.58 || dice() < 0.12 ? 4 : 6;
      this.from = w.phase; whole = this.steps / w.cadence;
    }
    const rests = this.steps ? 0 : 0.24 * smooth(0.45, 0.02, need), share = this.steps ? 0.5 : 0.4 + 0.06 * need;
    const now: Breathing = { k: this.count, nosein, noseout, in: whole * (1 - rests) * share, out: whole * (1 - rests) * (1 - share), rest: whole * rests, need, depth: this.steps ? 0.75 + 0.25 * own : depth, rare: null };
    if (this.startled) {
      this.startled = false; this.keep = this.keeps(); this.steps = 0;
      return { ...now, rare: 'catch', nosein: false, noseout: need < 0.3, in: 0.34, out: 2.1 - need, rest: 0.4, depth: 0.7 };
    }
    const rare = this.rare(w, need);
    if (rare) {
      this.last = { kind: rare, at: this.age }; this.lately.set(rare, this.age); this.steps = 0; now.rare = rare;
      if (rare === 'sniff') Object.assign(now, { nosein: true, in: 0.75, rest: Math.max(0.5, now.rest) });
      if (rare === 'cough') Object.assign(now, { nosein: false, noseout: false, in: 0.42, out: 1.25, rest: 0.25, depth: 1 });
      if (rare === 'shiver') Object.assign(now, { nosein: true, noseout: false, in: 1, out: 2.1, rest: 0.8, depth: 0.8 });
      if (rare === 'hands') Object.assign(now, { nosein: true, noseout: false, in: 1.1, out: 2.5, rest: 0.5, depth: 1 });
      if (rare === 'sigh' || rare === 'relief') Object.assign(now, { nosein: true, noseout: false, in: 1.7, out: rare === 'relief' ? 3.1 : 2.5, rest: 1.1, depth: 0.95 });
    }
    // Standing with one's hands on one's knees: every few breaths a deep one.
    else if (!w.running && this.worn > 0.3 && need > 0.27 && dice() < 0.17) Object.assign(now, { nosein: false, noseout: false, in: 1.4 + 0.5 * dice(), out: 2 + 0.9 * dice(), rest: 0.15, depth: 1 });
    return now;
  }

  /** By chance, never the same twice running, and never soon after another. */
  private rare(w: Work, need: number): Rare | null {
    // Three steps into the house, whatever else was going to happen.
    if (!this.relieved && this.inside > 2.5 && need < 0.5) { this.relieved = true; if (this.ripe('relief')) return 'relief'; }
    if (this.age - this.last.at < APART) return null;
    const out = this.warm < 0.5, stands = this.still, odds: [Rare, number][] = [
      ['cough', out && this.worn > 0.4 ? (w.running ? 0.035 : 0.11) : 0],
      ['sniff', out && this.cold > 30 && need < 0.4 ? 0.09 : !out && this.inside < 60 && this.cold > 30 ? 0.05 : 0],
      ['shiver', out && stands > 45 && need < 0.15 ? 0.09 : 0], ['hands', out && stands > 25 && need < 0.2 ? 0.07 : 0],
      ['sigh', !w.running && need < 0.15 ? (out ? 0.012 : 0.022) : 0],
    ];
    for (const [kind, odd] of odds) if (odd && kind !== this.last.kind && this.ripe(kind) && this.chance() < odd) return kind;
    return null;
  }
  private ripe(kind: Rare): boolean { return this.age - (this.lately.get(kind) ?? -1e9) > AGAIN[kind]; }

  /** Counted breaths: past INHALE of each, air leaves. */
  get breaths(): number { return this.count + this.part; }
  /** Breaths a second, at the pace of the present one. */
  get pace(): number { const { now } = this; return 1 / (now.in + now.out + now.rest); }

  /** How full they are, 0 to 1. A trembling one empties by fits. */
  full(): number {
    const I = Lungs.INHALE, b = this.part;
    if (b < I) return 0.5 - 0.5 * Math.cos((Math.PI * b) / I);
    const { now } = this, going = clamp(((b - I) / (1 - I)) * ((now.out + now.rest) / now.out));
    return 0.5 + 0.5 * Math.cos(Math.PI * going) + (now.rare === 'shiver' ? 0.05 * Math.sin(this.since * 41) * Math.sin(Math.PI * going) : 0);
  }
}
