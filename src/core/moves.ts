import type { Intent } from './walker';

/** A scripted visitor, so the same movement can be filmed, timed and plotted. `at` is seconds in; `turn` is where the view has turned to. */
export interface Move { warm: number; intent(at: number): Intent; turn?(at: number): number }

const still: Intent = { ahead: 0, right: 0, brisk: false }, walk: Intent = { ahead: 1, right: 0, brisk: false }, run: Intent = { ...walk, brisk: true };
/** The way a hand moves a mouse: from 0 at a to 1 at b without a jerk. */
const sweep = (t: number, a: number, b: number) => { const x = Math.min(1, Math.max(0, (t - a) / (b - a))); return x * x * x * (x * (x * 6 - 15) + 10); };

/** `warm` seconds are lived through before the first frame. */
export const MOVES: Record<string, Move> = {
  walk: { warm: 0, intent: () => walk },
  run: { warm: 4, intent: () => run },
  stand: { warm: 2, intent: () => still },
  start: { warm: 1, intent: (t) => (t < 1 ? still : walk) },
  stop: { warm: 4, intent: (t) => (t < 1 ? walk : still) },
  halt: { warm: 6, intent: (t) => (t < 1.5 ? run : still) },
  turn: { warm: 3, intent: () => walk, turn: (t) => 0.9 * sweep(t, 0.8, 1.7) - 1.7 * sweep(t, 2.6, 3.8) + 0.8 * sweep(t, 4.6, 5.6) },
  look: { warm: 1, intent: () => still, turn: (t) => 1.5 * sweep(t, 0.5, 1.5) - 1.5 * sweep(t, 3, 4.2) },
  back: { warm: 6, intent: (t) => (t < 0.5 ? walk : still), turn: (t) => Math.PI * sweep(t, 2.2, 3.2) },
  trip: { warm: 1, intent: (t) => (t < 0.8 || t > 7 ? still : t < 3.8 ? walk : run) },
};
