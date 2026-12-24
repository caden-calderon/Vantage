/**
 * What is remembered of five carols: a bar or two each, never the end of anything. All of them are free for everyone:
 *   Silent Night: Franz Xaver Gruber, 1818. O Tannenbaum: a folk tune, in print by 1799, with these words since 1824. What Child Is This: "Greensleeves", about 1580.
 *   It Came Upon the Midnight Clear: Richard Storrs Willis, 1850. In the Bleak Midwinter: Gustav Holst (1874 to 1934), "Cranham", The English Hymnal, 1906.
 */

/** The harmonies a pad may lie on: semitones over the low key note, bass first. */
export const CHORDS = {
  home: [0, 7, 16, 19], bright: [0, 7, 14, 16], below: [5, 12, 16, 21], dark: [-3, 4, 12, 16], open: [-5, 2, 11, 14], near: [2, 9, 12, 17],
} as const;
export type Chord = keyof typeof CHORDS;

export interface Fragment {
  /** Semitones from the key note, and beats until the next one. */
  notes: readonly (readonly [number, number])[];
  /** Seconds a beat. */
  beat: number;
  /** What it lies on, and what may lie under it as it dies away. */
  on: Chord; then: Chord;
  /** How many of its first notes make sense alone, at least. */
  least: number;
}

const f = (beat: number, on: Chord, then: Chord, least: number, ...notes: [number, number][]): Fragment => ({ beat, on, then, least, notes });

export const FRAGMENTS: readonly Fragment[] = [
  // Silent Night, in slow eighths.
  f(0.62, 'home', 'home', 4, [7, 1.5], [9, 0.5], [7, 1], [4, 3]),
  f(0.62, 'open', 'home', 3, [14, 2], [14, 1], [11, 3], [12, 2], [12, 1], [7, 3]),
  f(0.62, 'below', 'home', 5, [9, 2], [9, 1], [12, 1.5], [11, 0.5], [9, 1], [7, 1.5], [9, 0.5], [7, 1], [4, 3]),
  f(0.66, 'home', 'open', 2, [12, 3], [16, 3], [12, 1.5], [7, 0.5], [4, 1], [7, 1.5], [5, 0.5], [2, 1]),
  // O Tannenbaum, in quarters.
  f(0.98, 'home', 'bright', 4, [-5, 0.5], [0, 0.75], [0, 0.25], [0, 1], [2, 1], [4, 0.75], [4, 0.25], [4, 2]),
  f(0.98, 'open', 'home', 3, [2, 0.5], [4, 0.5], [5, 1], [-1, 1], [2, 1], [0, 2]),
  f(0.98, 'below', 'near', 4, [7, 0.5], [7, 0.5], [4, 0.5], [9, 1.5], [7, 0.5], [7, 0.5], [5, 0.5], [5, 1.5]),
  // What Child Is This, on the sixth below.
  f(0.6, 'dark', 'open', 4, [-3, 1], [0, 2], [2, 1], [4, 1.5], [5, 0.5], [4, 1], [2, 2], [-1, 1], [-5, 3]),
  f(0.6, 'home', 'dark', 1, [7, 3], [7, 2], [4, 1], [2, 2], [-1, 1], [-5, 1.5], [-3, 0.5], [-1, 1], [0, 2], [-3, 3]),
  // It Came Upon the Midnight Clear.
  f(0.6, 'home', 'below', 3, [-5, 1], [4, 2], [-1, 1], [2, 1], [0, 1], [-3, 1], [-5, 2], [-3, 1], [-5, 3]),
  f(0.6, 'dark', 'open', 5, [-5, 1], [-3, 1], [-1, 1], [0, 1], [0, 1], [2, 1], [4, 1], [2, 4]),
  // In the Bleak Midwinter.
  f(0.92, 'home', 'dark', 4, [4, 1.5], [5, 0.5], [7, 1], [4, 1], [2, 2], [0, 2]),
  f(0.92, 'near', 'open', 4, [2, 1.5], [4, 0.5], [2, 1], [-3, 1], [2, 4]),
];

const SCALE = [0, 2, 4, 5, 7, 9, 11];
/** So many steps of the scale up or down from a note of it. */
export function steps(note: number, by: number): number {
  const octave = Math.floor(note / 12), at = SCALE.indexOf(note - 12 * octave);
  if (at < 0) return note - 12;
  const n = at + by;
  return 12 * (octave + Math.floor(n / 7)) + SCALE[((n % 7) + 7) % 7];
}
