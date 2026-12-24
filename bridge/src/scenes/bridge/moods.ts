import { ClampToEdgeWrapping, Color, DataTexture, DataUtils, HalfFloatType, LinearFilter, RGBAFormat, RepeatWrapping, Vector3, Vector4 } from 'three/webgpu';
import { sampler, texture, uniform } from 'three/tsl';
import { shader } from '../../core/shader';
import type { Lean } from '../../audio/lean';
import { SWELL, WRAP } from './layout';

type RGB = [number, number, number];
/** The colour of one stretch of the bridge, and the weather that goes with it. Colours are light, not paint: linear, before the film curve. */
export interface Mood {
  name: string;
  /** What the lamps throw on stone; what the air glows with, and so what falls on the deck; and what flakes give back. */
  lamp: RGB; air: RGB; flake: RGB;
  /** Light that is not the lamps'. Left out: this place has only its lamps, as it was filmed. */
  other?: Other;
  /** Where the brightest lights end up on film, and what the darkest parts lean to. */
  burn: RGB; shade: RGB;
  /** Against the first mood's: how thick the air is, how much snow falls, how hard the wind blows across, how fast it all comes down. */
  haze: number; snowfall: number; wind: number; fall: number;
  /** How the sound leans; src/audio/lean.ts says what the numbers do. */
  sound: Lean;
}

/** Which of the baked lights (tools/lights.py) a mood is lit by, and what its air glows with. Every hill has its own mix, so on each the light comes from other places. */
export interface Other {
  /** What the haze glows with: the lamp strips, a low sky on one side (above 0 toward +x, below 0 toward -x), the ice, and evenly from all round. */
  glow: { strips: number; sky?: number; ice?: number; even?: number };
  /** Light on stone and snow: from a low sky to the right as the bridge is first seen, and to the left; from high up; from the ice below. */
  east?: RGB; west?: RGB; high?: RGB; below?: RGB;
  /** The lamps' light where it only arrives by way of other stone. */
  faint?: RGB;
  /** The haze looking away from a low sky, and up. */
  away?: RGB;
  /** How strongly the fires along the railing burn. */
  fires?: number;
  /** 1: the strips are dead but for a stretch here and there. */
  failing?: number;
}

const AMBER: RGB = [1.0, 0.465, 0.064];
export const MOODS: Mood[] = [
  // The bridge as it was filmed.
  { name: 'amber', lamp: AMBER, air: AMBER, flake: AMBER, burn: [1, 0.91, 0.62], shade: [1, 1, 1], haze: 1, snowfall: 1, wind: 1, fall: 1,
    sound: { wind: 1, snowfall: 1, air: 0, hum: 1, pitch: 0, buzz: 0, key: 0, warmth: 0, density: 1, tone: 0 } },
  // The same bridge in a cool grade, as it was filmed too: lamps still pale, the air sea green, and denser snow.
  { name: 'teal', lamp: [0.8, 0.92, 0.5], air: [0.034, 0.5, 0.6], flake: [0.16, 0.62, 0.68], burn: [0.95, 1, 0.86], shade: [0.9, 0.8, 1.05], haze: 1, snowfall: 1.3, wind: 0.75, fall: 0.9,
    other: { glow: { strips: 1 }, faint: [0.12, 0.5, 0.5] },
    sound: { wind: 0.7, snowfall: 1.35, air: 0.35, hum: 0.8, pitch: 2, buzz: 0.35, key: 2, warmth: -0.6, density: 0.75, tone: 0.3 } },
  // Small warm fires in a deep blue night.
  { name: 'blue', lamp: [0, 0, 0], air: [0.03, 0.115, 0.34], flake: [0.2, 0.26, 0.46], burn: [1, 0.86, 0.58], shade: [0.75, 0.85, 1], haze: 0.8, snowfall: 0.8, wind: 0.5, fall: 0.75,
    other: { glow: { strips: 0, even: 0.06 }, high: [0.0014, 0.0045, 0.0135], east: [0.003, 0.0028, 0.005], west: [0.003, 0.0028, 0.005], fires: 1 },
    sound: { wind: 0.55, snowfall: 0.9, air: 0.15, hum: 1.1, pitch: 0, buzz: -0.25, key: 5, warmth: 0.8, density: 0.9, tone: -0.1 } },
  // The lamps have all but failed: what is left has hardly any colour.
  { name: 'dark', lamp: [0.15, 0.142, 0.115], air: [0.075, 0.084, 0.092], flake: [0.2, 0.21, 0.22], burn: [1, 0.98, 0.94], shade: [0.9, 0.95, 1], haze: 1.1, snowfall: 0.6, wind: 0.15, fall: 0.6,
    other: { glow: { strips: 0.55, even: 0.035, sky: -0.22 }, high: [0.0034, 0.0038, 0.0043], west: [0.038, 0.045, 0.054], failing: 1 },
    sound: { wind: 0.2, snowfall: 0.6, air: -0.45, hum: 0.55, pitch: -7, buzz: -0.8, key: -7, warmth: -0.9, density: 0.4, tone: -0.9 } },
  // Thick and nearly still.
  { name: 'red', lamp: [0, 0, 0], air: [0.4, 0.0085, 0.006], flake: [0.72, 0.04, 0.025], burn: [1, 0.5, 0.26], shade: [1, 0.7, 1], haze: 1.25, snowfall: 0.7, wind: 0.35, fall: 0.6,
    other: { glow: { strips: 0, ice: 0.62, even: 0.012 }, below: [0.8, 0.05, 0.012], high: [0.004, 0.0002, 0.00015], east: [0.0045, 0.0002, 0.00015], west: [0.0045, 0.0002, 0.00015] },
    sound: { wind: 0.25, snowfall: 0.45, air: -0.8, hum: 1.25, pitch: -5, buzz: -0.6, key: -5, warmth: 0.5, density: 0.55, tone: -0.7 } },
  // A dawn that has not come yet, on the way back to amber.
  { name: 'rose', lamp: [0, 0, 0], air: [0.34, 0.155, 0.2], flake: [0.4, 0.23, 0.24], burn: [1, 0.9, 0.78], shade: [0.85, 0.75, 1.1], haze: 0.9, snowfall: 1.1, wind: 1.25, fall: 1,
    other: { glow: { strips: 0, sky: 0.5, even: 0.012 }, east: [0.125, 0.052, 0.04], west: [0.002, 0.002, 0.0045], high: [0.004, 0.0036, 0.0085], away: [0.1, 0.09, 0.2] },
    sound: { wind: 1.25, snowfall: 1.1, air: 0.15, hum: 0.9, pitch: -2, buzz: 0, key: -2, warmth: 0.4, density: 1.1, tone: 0.2 } },
];

/** Half the length of the stretch over which one mood melts into the next, as a share of a swell. */
const MELT = 0.17;

/**
 * Which mood it is at a place: whole numbers are moods, and between them one melts into the next. Every hill has one, and they
 * meet in the hollows, so from each crest the next colour lies below. wave: a change made by hand, running outward from where it began (place, reach, how many moods).
 */
export const moodAt = shader<'float'>(`
fn moodAt(z: f32, stage: f32, wave: vec3f) -> f32 {
  let s = z * ${(-1 / SWELL).toFixed(8)}; let k = floor(s);
  return stage + k + smoothstep(${0.5 - MELT}, ${0.5 + MELT}, s - k) + wave.z * (1.0 - smoothstep(wave.y - 28.0, wave.y, abs(z - wave.x)));
}`);

/** What can be asked of a mood by place. `air` is the haze's colour; `spill` is what that haze throws on stone and snow when the lamps light it. */
export const INKS = ['lamp', 'air', 'flake', 'spill', 'faint', 'east', 'west', 'high', 'below', 'away', 'glow'] as const;
export const ink = (name: (typeof INKS)[number]) => `${INKS.indexOf(name)}.0`;

/** A colour of a mood, or between two. row: a place in INKS. */
export const tint = shader<'vec3'>(`
fn tint(mood: f32, row: f32, inks: texture_2d<f32>, inkS: sampler) -> vec3f {
  return textureSampleLevel(inks, inkS, vec2f((mood + 0.5) / ${MOODS.length}.0, (row + 0.5) / ${INKS.length}.0), 0.0).rgb;
}`);

/** The same with its fourth number: for `lamp`, how much there is besides the lamps, for `spill`, how far the strips are failing (below 0: they are not, but their light is `faint` where it only comes by way of other stone). The row `glow` is four shares: strips (below 0: failing ones), low sky, ice, even. */
export const ink4 = shader<'vec4'>(`
fn ink4(mood: f32, row: f32, inks: texture_2d<f32>, inkS: sampler) -> vec4f {
  return textureSampleLevel(inks, inkS, vec2f((mood + 0.5) / ${MOODS.length}.0, (row + 0.5) / ${INKS.length}.0), 0.0);
}`);

/** How much of a failing strip still burns at a place: a few metres now and then, seldom on both sides at once. side: 1 or -1. */
export const alive = shader<'float'>(`
fn alive(z: f32, side: f32) -> f32 {
  let a = z * ${((2 * Math.PI) / WRAP).toFixed(8)};
  let s = sin(a * 23.0 + side * 1.9) + sin(a * 37.0 - side * 0.8) + 0.8 * sin(a * 61.0 + side * 2.6);
  return smoothstep(0.75, 1.7, s);
}`);

/** The strips' light at a place. failing: as `spill` has it. */
export const burnt = shader<'vec3'>(`
fn burnt(lamp: vec3f, failing: f32, z: f32, side: f32) -> vec3f { if (failing <= 0.0) { return lamp; } return lamp * mix(1.0, alive(z, side), failing); }`, [alive]);

const NONE: RGB = [0, 0, 0];
/** A mood's rows of the picture `tint` reads. */
function rows(m: Mood): Record<(typeof INKS)[number], number[]> {
  const o = m.other, g = o?.glow ?? { strips: 1 };
  return {
    lamp: [...m.lamp, o && (o.east || o.west || o.high || o.below || o.fires) ? 1 : 0], air: [...m.air, 1], flake: [...m.flake, 1], spill: [...m.air.map((v) => v * g.strips), o?.failing ?? (o?.faint ? -1 : 0)], faint: [...(o?.faint ?? m.lamp), 1],
    east: [...(o?.east ?? NONE), 1], west: [...(o?.west ?? NONE), 1], high: [...(o?.high ?? NONE), 1], below: [...(o?.below ?? NONE), 1], away: [...(o?.away ?? m.air), 1],
    glow: [o?.failing ? -g.strips : g.strips, g.sky ?? 0, g.ice ?? 0, g.even ?? 0],
  };
}

/** Metres a second a change by hand runs along the bridge, and how far it goes before it is everywhere. */
const RUN = 34, EVERYWHERE = 300;

/** The bridge's moods, laid out along it. */
export class Moods {
  /** Moods passed that the place itself does not know of: laps of the bridge, and changes by hand. */
  readonly stage = uniform(0);
  readonly wave = uniform(new Vector3(0, 0, 0));
  readonly burn = uniform(new Color(...MOODS[0].burn));
  readonly shade = uniform(new Color(...MOODS[0].shade));
  /** Colours at the eye, for what is close to it. */
  readonly lamp = uniform(new Color(...AMBER));
  readonly air = uniform(new Color(...AMBER));
  /** What the haze glows with at the eye: strips, low sky, ice, even. */
  readonly glow = uniform(new Vector4(1, 0, 0, 0));
  /** Each a mood's figure at the eye, against the first mood's. */
  now = { haze: 1, snowfall: 1, wind: 1, fall: 1 };
  readonly sound: Lean = { ...MOODS[0].sound };
  /** Which mood the eye is in, as `moodAt` counts. */
  mood = 0;
  readonly inks: DataTexture;
  /** Where changes asked for during another began. */
  private queued: number[] = [];

  constructor() {
    const n = MOODS.length, data = new Uint16Array(n * INKS.length * 4);
    MOODS.forEach((m, i) => { const r = rows(m); INKS.forEach((name, row) => data.set(r[name].map((v) => DataUtils.toHalfFloat(v)), (row * n + i) * 4)); });
    this.inks = new DataTexture(data, n, INKS.length, RGBAFormat, HalfFloatType);
    this.inks.wrapS = RepeatWrapping; this.inks.wrapT = ClampToEdgeWrapping;
    this.inks.minFilter = this.inks.magFilter = LinearFilter;
    this.inks.needsUpdate = true;
  }

  /** What `moodAt` and `tint` read. */
  get place() { return { stage: this.stage, wave: this.wave }; }
  get paints() { const t = texture(this.inks); return { inks: t, inkS: sampler(t) }; }

  /** The walker was moved along the bridge by so many metres. */
  moved(z: number): void { this.stage.value += z / SWELL; this.wave.value.x += z; this.queued = this.queued.map((q) => q + z); }

  /** Change to the next mood everywhere, starting here. */
  next(z: number): void {
    if (this.wave.value.z) this.queued.push(z);
    else this.wave.value.set(z, 0, 1);
  }

  /** `moodAt`, for the page. */
  at(z: number): number {
    const w = this.wave.value, s = -z / SWELL, k = Math.floor(s), smooth = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    return this.stage.value + k + smooth(0.5 - MELT, 0.5 + MELT, s - k) + w.z * (1 - smooth(w.y - 28, w.y, Math.abs(z - w.x)));
  }

  /** How strongly fires burn at a place. */
  firesAt(z: number): number {
    const m = this.at(z), i = Math.floor(m), n = MOODS.length, of = (k: number) => MOODS[((k % n) + n) % n].other?.fires ?? 0;
    return of(i) + (of(i + 1) - of(i)) * (m - i);
  }

  update(dt: number, z: number): void {
    const w = this.wave.value, n = MOODS.length;
    if (w.z) {
      w.y += dt * RUN * (1 + this.queued.length * 2);
      if (w.y > EVERYWHERE) { this.stage.value = (this.stage.value + w.z) % n; const from = this.queued.shift(); w.set(from ?? z, 0, from === undefined ? 0 : 1); }
    }
    const m = this.mood = this.at(z);
    const i = Math.floor(m), f = m - i, a = MOODS[((i % n) + n) % n], b = MOODS[(((i + 1) % n) + n) % n];
    const ink = (u: { value: Color }, p: RGB, q: RGB) => u.value.setRGB(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f);
    ink(this.burn, a.burn, b.burn); ink(this.shade, a.shade, b.shade); ink(this.lamp, a.lamp, b.lamp); ink(this.air, a.air, b.air);
    const p = rows(a), q = rows(b), mix = (x: number, y: number) => x + (y - x) * f;
    this.glow.value.fromArray(p.glow.map((v, j) => mix(v, q.glow[j])));
    for (const key of ['haze', 'snowfall', 'wind', 'fall'] as const) this.now[key] = a[key] + (b[key] - a[key]) * f;
    for (const key of Object.keys(this.sound) as (keyof Lean)[]) this.sound[key] = a.sound[key] + (b.sound[key] - a.sound[key]) * f;
  }

  dispose(): void { this.inks.dispose(); }
}
