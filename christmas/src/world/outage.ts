/** Minutes in the neighborhood before the power goes by itself for the first time, and between that and the second; how likely there is a second. */
const FIRST = [2.5, 6], NEXT = [7, 13], AGAIN = 0.6;
/** Seconds one has to have been out of doors and among the houses without a break: never in a doorway, never on the way back out of the woods. */
const SETTLED = 12;

const between = ([a, b]: number[], r: number) => (a + (b - a) * r) * 60;

/** A line comes down somewhere under the snow, once or twice in a visit, while one is outside to see it. Only time spent out there counts. */
export class Outage {
  private left: number;
  private more: number;
  private out = 0;

  /** first: seconds until it, for trying it out. */
  constructor(private cut: () => void, first?: number, private random: () => number = Math.random) {
    this.left = first ?? between(FIRST, random());
    this.more = 1 + (random() < AGAIN ? 1 : 0);
  }

  /** inside: 1 in a house; woods: 1 among the trees; dark: whether the street is without power now. */
  update(dt: number, inside: number, woods: number, dark: boolean): void {
    if (this.more <= 0) return;
    this.out = inside < 0.02 && woods < 0.25 && !dark ? this.out + dt : 0;
    if (!this.out) return;
    this.left -= dt;
    if (this.left > 0 || this.out < SETTLED) return;
    this.happened();
    this.cut();
  }

  /** Also when somebody asked for it: then the next one takes its time. */
  happened(): void { this.more--; this.left = between(NEXT, this.random()); this.out = 0; }
}
