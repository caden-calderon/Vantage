import cuts from './cuts.json';

/** A row of short sounds in one file. tools/audio/cut.py makes the files and the table of where each sound lies. */
export type Row = keyof typeof cuts;
export interface Cut { at: number; for: number;
  /** Notes: their pitch. Breaths: drawn in. Speech: whose. Swing: on its way back. Switches: which. */
  midi?: number; in?: boolean; who?: number; back?: boolean; what?: string }

export const MUSIC: Row[] = ['celesta', 'bowed'];
/** Nobody needs these in the first minute: the inside of the house, what goes on behind windows, a far train. They come once the place itself can be heard. */
export const LATER: Row[] = ['call', 'dog', 'bell', 'toll', 'piano', 'stirred', 'carpet', 'wood', 'lino', 'tile', 'concrete', 'wet', 'drip', 'fridge', 'blower', 'duct', 'creak', 'draft', 'monitor', 'runout', 'fire', 'static', 'rumble', 'steam', 'knock', 'icebox', 'kettle', 'ember', 'line', 'frost', 'glass', 'study', 'yard', 'meanwhile'];
/** And these only for whoever comes near what makes them: they are asked for by name (Shelf.want). */
export const RARE: Row[] = ['disc', 'band', 'tails', 'guests', 'machine', 'night', 'offhook', 'branch', 'tape', 'rails', 'caller'];
export const AMBIENCE = (Object.keys(cuts) as Row[]).filter((r) => !MUSIC.includes(r) && !LATER.includes(r) && !RARE.includes(r));
/** What is only ever heard dulled is kept at a lower rate: seven minutes of old records would take 80 MB otherwise. */
const RATES: Partial<Record<Row, number>> = { song: 16000, talk: 16000, laugh: 16000, sting: 16000, horn: 16000, breeze: 16000, vent: 24000, bowed: 16000,
  fridge: 16000, blower: 24000, draft: 16000, monitor: 16000, runout: 16000, fire: 16000, static: 16000, disc: 16000, band: 16000, guests: 24000, machine: 16000, night: 16000, offhook: 16000, tape: 16000, branch: 16000, study: 24000, yard: 24000, rumble: 8000,
  steam: 24000, icebox: 16000, kettle: 16000, line: 16000, call: 16000, dog: 16000, bell: 24000, toll: 8000, piano: 24000, stirred: 8000, meanwhile: 24000, rails: 24000, breath: 24000, caller: 16000 };

/** The recordings: fetched early, decoded when there is something to play them on. */
export class Shelf {
  private files = new Map<Row, Promise<ArrayBuffer>>();
  private buffers = new Map<Row, AudioBuffer>();

  fetch(rows: Row[]): void {
    for (const row of rows) {
      if (this.files.has(row)) continue;
      const file = fetch(`${import.meta.env.BASE_URL}audio/${row}.ogg`).then((r) => { if (!r.ok) throw new Error(`audio/${row}.ogg: ${r.status}`); return r.arrayBuffer(); });
      // Whoever decodes it hears about a failure; until then it is not an unhandled one.
      file.catch(() => undefined);
      this.files.set(row, file);
    }
  }

  async decode(ctx: BaseAudioContext, rows: Row[]): Promise<void> {
    this.fetch(rows);
    await Promise.all(rows.map(async (row) => {
      if (this.buffers.has(row)) return;
      const rate = RATES[row], decoder = rate ? new OfflineAudioContext(1, 1, rate) : ctx;
      try { this.buffers.set(row, await decoder.decodeAudioData((await this.files.get(row)!).slice(0))); }
      catch (e) { this.files.delete(row); throw e; }
      // Decoded once is enough: the packed file can go.
      this.files.set(row, Promise.resolve(new ArrayBuffer(0)));
    }));
  }

  private wanted = new Set<Row>();
  /** Fetches and unpacks it behind what plays, once; it is there when it is there. */
  want(ctx: BaseAudioContext, row: Row): void {
    if (this.wanted.has(row) || this.buffers.has(row)) return;
    this.wanted.add(row);
    this.decode(ctx, [row]).catch((e: unknown) => console.error('A sound is missing:', e));
  }

  cuts(row: Row): Cut[] { return cuts[row]; }

  has(row: Row): boolean { return this.buffers.has(row); }

  source(ctx: BaseAudioContext, row: Row): AudioBufferSourceNode {
    const node = ctx.createBufferSource();
    node.buffer = this.buffers.get(row)!;
    return node;
  }
}

/** Draws from a set without coming back to anything it gave lately. */
export class Deck<T> {
  private lately: T[] = [];
  constructor(private all: T[], private random: () => number) {}
  draw(): T {
    const rest = this.all.filter((c) => !this.lately.includes(c)), one = rest[Math.floor(this.random() * rest.length)];
    this.lately.push(one);
    if (this.lately.length > this.all.length * 0.5) this.lately.shift();
    return one;
  }
}

export const db = (v: number): number => 10 ** (v / 20);
export const clamp = (v: number, a = 0, b = 1): number => Math.max(a, Math.min(b, v));
export const smooth = (a: number, b: number, v: number): number => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };

/** Leads a parameter somewhere without a click, and leaves it alone when it is already there. */
export class Dial {
  private last = NaN;
  /** `coarse` moves it in steps of 3 ms: inaudible for a filter's settings, and far cheaper than a new filter for every sample. */
  constructor(private param: AudioParam, private lag = 0.12, coarse = false) { if (coarse) param.automationRate = 'k-rate'; }
  set(value: number, now: number): void {
    if (Math.abs(value - this.last) <= Math.abs(this.last) * 0.004 + 1e-6) return;
    if (Number.isNaN(this.last)) this.param.setValueAtTime(value, now); else this.param.setTargetAtTime(value, now, this.lag);
    this.last = value;
  }
  /** Forgets what was still to come: for what may change its mind halfway. */
  clear(now: number): void { this.param.cancelScheduledValues(now); this.last = NaN; }
  /** At once, at another pace than its own. */
  jump(value: number, now: number, lag: number): void { this.param.setTargetAtTime(value, now, lag); this.last = value; }
}

/** Grains of noise, -1 to 1, always the same ones. */
export function grains(seed: number): () => number {
  let a = seed | 0;
  return () => { a = Math.imul(a ^ (a >>> 15), 0x2c1b3c6d) + 0x6d2b79f5 | 0; let t = a; t = Math.imul(t ^ (t >>> 12), 0x297a2d39); return ((t ^ (t >>> 15)) >>> 0) / 2147483648 - 1; };
}

/** Lets go of a chain of nodes once its source has finished. */
export function release(source: AudioScheduledSourceNode, ...nodes: AudioNode[]): void {
  source.onended = () => { source.disconnect(); for (const n of nodes) n.disconnect(); };
}
