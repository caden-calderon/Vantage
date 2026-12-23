import cuts from './cuts.json';

/** A row of short sounds in one file. tools/audio/cut.py makes the files and the table of where each sound lies. */
export type Row = keyof typeof cuts;
export interface Cut { at: number; for: number; midi?: number; in?: boolean }

export const AMBIENCE: Row[] = ['deep', 'packed', 'quick', 'scuff', 'cloth', 'breath', 'hush', 'breeze', 'crack', 'clap', 'thunder'];
export const MUSIC: Row[] = ['zither', 'piano', 'bowed'];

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
      try { this.buffers.set(row, await ctx.decodeAudioData((await this.files.get(row)!).slice(0))); }
      catch (e) { this.files.delete(row); throw e; }
      // Decoded once is enough: the packed file can go.
      this.files.set(row, Promise.resolve(new ArrayBuffer(0)));
    }));
  }

  cuts(row: Row): Cut[] { return cuts[row]; }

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
}

/** Lets go of a chain of nodes once its source has finished. */
export function release(source: AudioScheduledSourceNode, ...nodes: AudioNode[]): void {
  source.onended = () => { source.disconnect(); for (const n of nodes) n.disconnect(); };
}
