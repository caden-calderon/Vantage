import { clamp } from './shelf';

/**
 * How the sound leans with the mood of a place. Every number is against the first mood, amber, whose sound is the default, and may
 * change every frame: the sound follows at its own pace, over some twenty seconds.
 *
 * | number   | range      | amber | what it does |
 * | wind     | 0 to 1.5   | 1 | how much of the breeze there is, and how far its gusts open up; 0 is still air |
 * | snowfall | 0 to 1.5   | 1 | the crackle of flakes on the hood and the hush round it; 0 leaves only the hush of snow already lying |
 * | air      | -1 to 1    | 0 | how bright the air is: below 0 thick, the treble gone; above 0 thin and glassy |
 * | hum      | 0 to 1.5   | 1 | how loud the lamps hum |
 * | pitch    | -7 to 7    | 0 | semitones the hum lies higher or lower |
 * | buzz     | -1 to 1    | 0 | character of the hum: below 0 round and dark, above 0 thin, with more of the electric edge |
 * | key      | -7 to 7    | 0 | semitones the music moves. It waits until the number has settled near a whole one, then moves where the harmony turns. |
 * |          |            |   | -5, 5, -7 and 7 share four of the tune's five notes with amber, -2 and 2 three |
 * | warmth   | -1 to 1    | 0 | which harmonies the music seeks: above 0 the warm ones, below 0 the open and far ones |
 * | density  | 0.3 to 1.5 | 1 | how much the music says; less is longer silence between phrases |
 * | tone     | -1 to 1    | 0 | how bright its strings are: below 0 felted and dark |
 */
export interface Lean { wind: number; snowfall: number; air: number; hum: number; pitch: number; buzz: number; key: number; warmth: number; density: number; tone: number }

export const LEVEL: Readonly<Lean> = { wind: 1, snowfall: 1, air: 0, hum: 1, pitch: 0, buzz: 0, key: 0, warmth: 0, density: 1, tone: 0 };
const LEAST: Lean = { wind: 0, snowfall: 0, air: -1, hum: 0, pitch: -7, buzz: -1, key: -7, warmth: -1, density: 0.3, tone: -1 };
const MOST: Lean = { wind: 1.5, snowfall: 1.5, air: 1, hum: 1.5, pitch: 7, buzz: 1, key: 7, warmth: 1, density: 1.5, tone: 1 };
const NAMES = Object.keys(LEVEL) as (keyof Lean)[];

/** Seconds in which two thirds of a change have been made. */
const PACE = 7;

/** Follows what it is asked for, slowly. */
export class Leaning {
  /** Where the sound is now, and where it is going. */
  readonly now: Lean = { ...LEVEL };
  readonly goal: Lean = { ...LEVEL };
  private fresh = true;

  /** Numbers left out go back to amber's. */
  to(l: Partial<Lean>): void { for (const n of NAMES) this.goal[n] = clamp(l[n] ?? LEVEL[n], LEAST[n], MOST[n]); }

  update(dt: number): void {
    // Whatever it is told before it is first heard, it starts with.
    const k = this.fresh ? 1 : 1 - Math.exp(-dt / PACE);
    this.fresh = false;
    for (const n of NAMES) this.now[n] += (this.goal[n] - this.now[n]) * k;
  }
}
