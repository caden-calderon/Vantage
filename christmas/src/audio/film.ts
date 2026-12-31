import { seeded } from '../core/random';
import type { Step } from '../core/walker';
import type { Rolling } from './engine';
import { Mains } from './mains';
import { Music } from './music';
import type { World } from './neighborhood';
import { AMBIENCE, LATER, MUSIC, RARE, Shelf } from './shelf';
import { type Listener, Soundscape } from './soundscape';
import type { Surface, Underfoot } from './steps';
import { wav } from './testing';

/** What src/core/film.ts writes down of each frame. `up` is only there when some circuit's voltage has changed, `engine` when the signalman's train is about. */
export interface Moment extends Listener { gust: number; under: Underfoot; cover: number; zoom: number; focus: number; inside: number; up?: number[]; engine?: Rolling }
/** A take, as the ears had it: every sixtieth of a second, and what happened at which second. `lead` seconds of it lie before the first frame. */
export interface Trace { lead: number; moments: Moment[]; events: [at: number, what: string, value?: unknown][] }

/** Plays it back through the page's own soundscape and the camcorder's microphone. `music` instead of everything else gives the tune alone, over the same time. */
export async function score(trace: Trace, place: World, music = false, seed = 5): Promise<{ wav: string; bad: number }> {
  const rate = 48000, { moments, events, lead } = trace, seconds = moments.length / 60, ctx = new OfflineAudioContext(2, Math.ceil(seconds * rate), rate), shelf = new Shelf(), random = seeded(seed);
  await Promise.all([shelf.decode(ctx, [...AMBIENCE, ...LATER, ...RARE, ...(music ? MUSIC : [])]), music ? Music.prepare(ctx) : undefined]);
  const mains = new Mains([...new Set(place.sources.map((s) => s.circuit))]), scape = new Soundscape(ctx, shelf, place, mains, random), todo = [...events];
  if (music) { scape.near.disconnect(); scape.world.disconnect(); scape.home.input.disconnect(); }
  scape.camcorder.hold(true, true);
  if (music) scape.play(true);
  let up: number[] = [];
  const frame = (i: number) => {
    const m = moments[i];
    up = m.up ?? up;
    scape.home.within = m.inside;
    for (; todo.length && todo[0][0] <= i / 60 - lead + 1e-6; todo.shift()) {
      const [, what, value] = todo[0];
      if (what === 'step') { const { step, under, surface } = value as { step: Step; under: Underfoot; surface: Surface }; scape.step(step, under, m, surface); }
      if (what === 'cut') { mains.cut(); scape.cut(m); }
      if (what === 'back' && mains.back(value as number)) scape.back(value as number, m);
      if (what === 'bells') { const [from, long] = value as [{ x: number; z: number }, number]; scape.bells(from, long, m); }
      if (what === 'end' && !music) scape.camcorder.zoomEnd(value as -1 | 1);
      if (what === 'deed') { const [house, name] = value as [string, string]; scape.deed(house, name); }
      if (what === 'horn') scape.train();
      if (what === 'twelve') scape.twelve(value as number | undefined);
    }
    if (!music) { scape.camcorder.zoom(m.zoom); scape.camcorder.focus(m.focus); }
    scape.rolls(m.engine ?? null);
    scape.update(m, { gust: m.gust, underfoot: m.under, cover: m.cover, volts: (c) => up[c] ?? 1 });
  };
  frame(0);
  for (let i = 1; i < moments.length; i++) void ctx.suspend(i / 60).then(() => { try { frame(i); } catch (e) { console.error(e); } return ctx.resume(); });
  return wav(await ctx.startRendering(), lead);
}
