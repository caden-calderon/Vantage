import { ClampToEdgeWrapping, Color, DataTexture, DataUtils, HalfFloatType, LinearFilter, RGBAFormat, RepeatWrapping, Vector3 } from 'three/webgpu';
import { sampler, texture, uniform } from 'three/tsl';
import { shader } from '../../core/shader';
import type { Lean } from '../../audio/lean';
import { SWELL } from './layout';

type RGB = [number, number, number];
/** The colour of one stretch of the bridge, and the weather that goes with it. Colours are light, not paint: linear, before the film curve. */
export interface Mood {
  name: string;
  /** What the lamps throw on stone; what the air glows with, and so what falls on the deck; and what flakes give back. */
  lamp: RGB; air: RGB; flake: RGB;
  /** Where the brightest lights end up on film, and what the darkest parts lean to. */
  burn: RGB; shade: RGB;
  /** Against the first mood's: how thick the air is, how much snow falls, how hard the wind blows across, how fast it all comes down. */
  haze: number; snowfall: number; wind: number; fall: number;
  /** How the sound leans; src/audio/lean.ts says what the numbers do. */
  sound: Lean;
}

const AMBER: RGB = [1.0, 0.465, 0.064];
export const MOODS: Mood[] = [
  // The bridge as it was filmed.
  { name: 'amber', lamp: AMBER, air: AMBER, flake: AMBER, burn: [1, 0.91, 0.62], shade: [1, 1, 1], haze: 1, snowfall: 1, wind: 1, fall: 1,
    sound: { wind: 1, snowfall: 1, air: 0, hum: 1, pitch: 0, buzz: 0, key: 0, warmth: 0, density: 1, tone: 0 } },
  // The same bridge in a cool grade, as it was filmed too: lamps still pale, the air sea green, and denser snow.
  { name: 'teal', lamp: [0.8, 0.92, 0.5], air: [0.034, 0.5, 0.6], flake: [0.16, 0.62, 0.68], burn: [0.95, 1, 0.86], shade: [0.9, 0.8, 1.05], haze: 1, snowfall: 1.3, wind: 0.75, fall: 0.9,
    sound: { wind: 0.7, snowfall: 1.35, air: 0.35, hum: 0.8, pitch: 2, buzz: 0.35, key: 2, warmth: -0.6, density: 0.75, tone: 0.3 } },
  // Small warm fires in a deep blue night.
  { name: 'blue', lamp: [1.0, 0.42, 0.07], air: [0.03, 0.115, 0.34], flake: [0.2, 0.26, 0.46], burn: [1, 0.86, 0.58], shade: [0.75, 0.85, 1], haze: 0.8, snowfall: 0.8, wind: 0.5, fall: 0.75,
    sound: { wind: 0.55, snowfall: 0.9, air: 0.15, hum: 1.1, pitch: 0, buzz: -0.25, key: 5, warmth: 0.8, density: 0.9, tone: -0.1 } },
  // The lamps have all but failed: what is left has hardly any colour.
  { name: 'dark', lamp: [0.2, 0.2, 0.19], air: [0.075, 0.084, 0.092], flake: [0.2, 0.21, 0.22], burn: [1, 0.98, 0.94], shade: [0.9, 0.95, 1], haze: 1.1, snowfall: 0.6, wind: 0.15, fall: 0.6,
    sound: { wind: 0.2, snowfall: 0.6, air: -0.45, hum: 0.55, pitch: -7, buzz: -0.8, key: -7, warmth: -0.9, density: 0.4, tone: -0.9 } },
  // Thick and nearly still.
  { name: 'red', lamp: [0.95, 0.075, 0.018], air: [0.4, 0.0085, 0.006], flake: [0.72, 0.04, 0.025], burn: [1, 0.5, 0.26], shade: [1, 0.7, 1], haze: 1.25, snowfall: 0.7, wind: 0.35, fall: 0.6,
    sound: { wind: 0.25, snowfall: 0.45, air: -0.8, hum: 1.25, pitch: -5, buzz: -0.6, key: -5, warmth: 0.5, density: 0.55, tone: -0.7 } },
  // A dawn that has not come yet, on the way back to amber.
  { name: 'rose', lamp: [1.0, 0.52, 0.27], air: [0.34, 0.155, 0.2], flake: [0.62, 0.36, 0.34], burn: [1, 0.9, 0.78], shade: [0.85, 0.75, 1.1], haze: 0.9, snowfall: 1.1, wind: 1.25, fall: 1,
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

/** A colour of a mood, or between two. row: 0 lamp, 1 air, 2 flake. */
export const tint = shader<'vec3'>(`
fn tint(mood: f32, row: f32, inks: texture_2d<f32>, inkS: sampler) -> vec3f {
  return textureSampleLevel(inks, inkS, vec2f((mood + 0.5) / ${MOODS.length}.0, (row + 0.5) / 3.0), 0.0).rgb;
}`);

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
  /** Each a mood's figure at the eye, against the first mood's. */
  now = { haze: 1, snowfall: 1, wind: 1, fall: 1 };
  readonly sound: Lean = { ...MOODS[0].sound };
  /** Which mood the eye is in, as `moodAt` counts. */
  mood = 0;
  readonly inks: DataTexture;
  /** Where changes asked for during another began. */
  private queued: number[] = [];

  constructor() {
    const n = MOODS.length, data = new Uint16Array(n * 3 * 4);
    MOODS.forEach((m, i) => [m.lamp, m.air, m.flake].forEach((c, row) => data.set([...c, 1].map((v) => DataUtils.toHalfFloat(v)), (row * n + i) * 4)));
    this.inks = new DataTexture(data, n, 3, RGBAFormat, HalfFloatType);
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

  update(dt: number, z: number): void {
    const w = this.wave.value, n = MOODS.length;
    if (w.z) {
      w.y += dt * RUN * (1 + this.queued.length * 2);
      if (w.y > EVERYWHERE) { this.stage.value = (this.stage.value + w.z) % n; const from = this.queued.shift(); w.set(from ?? z, 0, from === undefined ? 0 : 1); }
    }
    const s = -z / SWELL, k = Math.floor(s), smooth = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const m = this.mood = this.stage.value + k + smooth(0.5 - MELT, 0.5 + MELT, s - k) + w.z * (1 - smooth(w.y - 28, w.y, Math.abs(z - w.x)));
    const i = Math.floor(m), f = m - i, a = MOODS[((i % n) + n) % n], b = MOODS[(((i + 1) % n) + n) % n];
    const ink = (u: { value: Color }, p: RGB, q: RGB) => u.value.setRGB(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f);
    ink(this.burn, a.burn, b.burn); ink(this.shade, a.shade, b.shade); ink(this.lamp, a.lamp, b.lamp); ink(this.air, a.air, b.air);
    for (const key of ['haze', 'snowfall', 'wind', 'fall'] as const) this.now[key] = a[key] + (b[key] - a[key]) * f;
    for (const key of Object.keys(this.sound) as (keyof Lean)[]) this.sound[key] = a.sound[key] + (b.sound[key] - a.sound[key]) * f;
  }

  dispose(): void { this.inks.dispose(); }
}
