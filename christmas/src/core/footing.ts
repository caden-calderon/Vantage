/** The steps under and before a body, seen along the way it goes. */
export interface Steps {
  /** Height a body carries itself at, over the treads: a slope where there are steps, not one push after another. */
  y: number;
  /** Rise over run along the way, up positive; and how deep a tread is, that way. */
  slope: number; run: number;
  /** How much of this is stairs: 0 on the flat, half at a single step, 1 with several. */
  stairs: number;
  /** Where on its tread the body is, 0 to 1. */
  at: number;
}

/** Metres looked ahead and behind, how closely, and how deep a tread is taken to be where there is only one edge. */
const REACH = 0.48, FINE = 0.04, TREAD = 0.28;
/** Metres: less is the ground's own unevenness, more is no step. */
const LOW = 0.07, HIGH = 0.32;
const N = Math.round(REACH / FINE);

/**
 * Reads the treads off the floor's height at (x, z), feet at y, going (dx, dz). Averaged over exactly one tread's depth a flight of steps is a straight line, and so is what a
 * climbing body does on the whole; what each leg adds to that is the gait's business.
 */
export function footing(height: (x: number, z: number, y?: number) => number, x: number, z: number, dx: number, dz: number, feet: number, out: Steps): Steps {
  const here = height(x, z, feet), at: number[] = [], low: number[] = [], high: number[] = [];
  // Edges by distance along the way; low is the height before each, high after it, as one goes.
  for (const way of [1, -1]) {
    let last = here, from = 0;
    for (let i = 1; i <= N; i++) {
      const s = i * FINE * way, h = height(x + dx * s, z + dz * s, last), rise = Math.abs(h - last);
      if (rise > HIGH) break;
      if (rise > LOW) {
        let a = from, b = s;
        for (let k = 0; k < 6; k++) { const m = (a + b) / 2; if (Math.abs(height(x + dx * m, z + dz * m, last) - last) > rise / 2) b = m; else a = m; }
        const e = (a + b) / 2;
        if (way > 0) { at.push(e); low.push(last); high.push(h); } else { at.unshift(e); low.unshift(h); high.unshift(last); }
      }
      last = h; from = s;
    }
  }
  out.y = here; out.slope = 0; out.run = TREAD; out.stairs = 0; out.at = 0.5;
  const n = at.length;
  if (!n) return out;
  const run = n > 1 ? (at[n - 1] - at[0]) / (n - 1) : TREAD, half = run / 2;
  // The mean height over one tread's depth about the body: every edge within it counts by how much of the window lies past it.
  let y = here, rise = 0;
  for (let i = 0; i < n; i++) {
    const step = high[i] - low[i], past = Math.min(1, Math.max(0, (half - at[i]) / run));
    y += at[i] > 0 ? step * past : -step * (1 - past);
    rise += step;
  }
  out.y = y; out.run = run;
  // One edge alone is a doorstep, or the first or last of a flight.
  out.stairs = n > 1 ? 1 : 0.5 * Math.min(1, Math.max(0, (REACH - Math.abs(at[0])) / 0.12));
  out.slope = n > 1 ? rise / n / run : (rise / (2 * REACH)) * out.stairs * 2;
  let before = -Infinity;
  for (const e of at) if (e <= 0) before = e;
  const next = at.find((e) => e > 0) ?? before + run;
  if (before === -Infinity) before = next - run;
  out.at = Math.min(1, Math.max(0, -before / Math.max(0.05, next - before)));
  return out;
}
