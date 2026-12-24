import { clamp } from './shelf';

/** How far each circuit is up, 0 to 1, as the page sees it. */
export type Volts = (circuit: number) => number;

/** Below this a circuit is off; a sodium lamp striking flickers a little above it. */
const OFF = 0.002, STRIKING = 0.004;

/**
 * What the mains does to sound. The page's lights sag for a quarter of a second when the power goes, but voices and motors are gone at once,
 * so from the moment of the cut a circuit is dead here until someone says it is back, or it is seen to rise by itself, as the street lamps do.
 */
export class Mains {
  private volts: Volts = () => 1;
  private dead = new Set<number>();
  /** Dead ones that have been seen right down. */
  private down = new Set<number>();

  constructor(private circuits: number[]) {}

  get dark(): boolean { return this.dead.size > 0; }
  /** How much of the neighborhood has power, 0 to 1. */
  get share(): number { return this.circuits.length ? this.circuits.reduce((sum, c) => sum + this.at(c), 0) / this.circuits.length : 1; }

  at(circuit: number): number { return this.dead.has(circuit) ? 0 : clamp(this.volts(circuit) || 0); }

  cut(): void { this.dead = new Set(this.circuits); this.down.clear(); }

  /** True if it had been off. Nothing is known of circuits without a sound of their own, so they are believed. */
  back(circuit: number): boolean { this.down.delete(circuit); return this.dead.delete(circuit) || !this.circuits.includes(circuit); }

  /** Which circuits have come up without a word since the last call. */
  update(volts: Volts): number[] {
    this.volts = volts;
    const risen: number[] = [];
    for (const c of this.dead) {
      const v = volts(c);
      if (v < OFF) this.down.add(c); else if (v > STRIKING && this.down.has(c)) risen.push(c);
    }
    for (const c of risen) this.back(c);
    return risen;
  }
}
