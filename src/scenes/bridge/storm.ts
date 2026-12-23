import { Color, Vector3 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { seeded } from '../../core/random';
import { shader } from '../../core/shader';

/** One swell of light inside the cloud: when it begins, how strong it is, how fast it comes and goes, and how far to one side. */
interface Stroke { at: number; strength: number; rise: number; fall: number; aside: number }

/** The strongest flash against the scene's other light. */
const BRIGHT = 0.24;
/** Metres a second through cold air. */
const SOUND = 325;
/** Seconds from one flash of lightning to the next, when they come by themselves. */
const APART: [number, number] = [90, 260];

/**
 * Lightning inside the snow clouds: nothing is seen but the cloud lit from within, and what that lights. Never more than three
 * swells in a second, each with a soft beginning, so that it reads as light and not as a fault; with reduced motion only one, slow and dim.
 */
export class Storm {
  /** Its light now. Black almost always, and then it costs nothing. */
  readonly flash = uniform(new Color(0, 0, 0));
  /** Unit vector toward it. */
  readonly toward = uniform(new Vector3(0, 0.5, -1));
  /** Comes by itself now and then. */
  on = false;
  /** Called when its sound arrives: how far off it was in metres, where in radians (0 is -z, right is positive), how strong. */
  onThunder: (distance: number, bearing: number, power: number) => void = () => {};
  /** Its direction is known and its light is a moment away: time to draw the shade it will throw. */
  gathering = true;
  readonly base = new Vector3(0.6, 0.5, -0.6).normalize();
  private strokes: Stroke[] = [];
  private age = 99;
  private heard: { left: number; distance: number; bearing: number; power: number }[] = [];
  private wait = 45;
  private rand = seeded(Math.floor(Math.random() * 1e9));

  constructor(private gentle = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches) {}

  /** `seed` repeats a certain one. `toward` is where the eye looks, radians: by hand it comes somewhere in view. */
  strike(seed?: number, facing?: number): void {
    if (this.age < 2.5 && seed === undefined) return;
    if (seed !== undefined) this.rand = seeded(seed);
    const r = this.rand, distance = 900 + 3200 * r() ** 1.4, near = 1 - (distance - 900) / 3200;
    // Over the lake to either side, seldom straight along the bridge: from there it throws the railing's shade across the deck.
    const bearing = facing === undefined ? (r() < 0.5 ? -1 : 1) * (0.5 + 1.9 * r()) : facing + (r() < 0.5 ? -1 : 1) * (0.35 + 0.4 * r());
    const high = 0.3 + 0.22 * r() + 0.16 * near, flat = Math.cos(high);
    this.base.set(Math.sin(bearing) * flat, Math.sin(high), -Math.cos(bearing) * flat);
    this.toward.value.copy(this.base);
    const power = 0.55 + 0.45 * near;
    this.strokes = [];
    if (this.gentle) this.strokes.push({ at: 0.1, strength: 0.4 * power, rise: 0.35, fall: 0.9, aside: 0 });
    else {
      let at = 0.1;
      if (r() < 0.75) { this.strokes.push({ at, strength: power * (0.3 + 0.25 * r()), rise: 0.03, fall: 0.06 + 0.04 * r(), aside: (r() - 0.5) * 0.35 }); at += 0.36 + 0.2 * r(); }
      this.strokes.push({ at, strength: power, rise: 0.025, fall: 0.11 + 0.06 * r(), aside: 0 });
      if (r() < 0.55) this.strokes.push({ at: at + 0.4 + 0.35 * r(), strength: power * (0.25 + 0.3 * r()), rise: 0.05, fall: 0.14 + 0.14 * r(), aside: (r() - 0.5) * 0.5 });
    }
    this.age = 0;
    this.heard.push({ left: distance / SOUND, distance, bearing, power });
    this.gathering = true;
  }

  /** `calm`: no weather for it here. `lit`: how bright this place is, 0 to 1; eyes used to the dark are spared the full force. */
  update(dt: number, calm = false, lit = 1): void {
    if (this.on && !calm && (this.wait -= dt) < 0) { this.wait = APART[0] + (APART[1] - APART[0]) * this.rand(); this.strike(); }
    for (const h of this.heard) if ((h.left -= dt) <= 0) this.onThunder(h.distance, h.bearing, h.power);
    this.heard = this.heard.filter((h) => h.left > 0);
    if (this.age > 6) return;
    this.age += dt;
    let sum = 0, aside = 0;
    for (const s of this.strokes) {
      const t = this.age - s.at;
      if (t <= 0) continue;
      const v = s.strength * (1 - Math.exp(-t / s.rise)) ** 2 * Math.exp(-t / s.fall);
      sum += v; aside += v * s.aside;
    }
    const turn = sum ? aside / sum : 0;
    if (sum < 0.0015) sum = 0;
    // Snow takes the blue out of it with distance, but it stays far colder than any lamp here.
    sum *= BRIGHT * (0.6 + 0.4 * lit);
    this.flash.value.setRGB(0.7 * sum, 0.8 * sum, 1.0 * sum);
    const c = Math.cos(turn), s = Math.sin(turn), b = this.base;
    this.toward.value.set(b.x * c - b.z * s, b.y, b.x * s + b.z * c);
  }

  get lit() { return { flash: this.flash, toward: this.toward }; }
}

/** The cloud along v, lit from within, and the falling snow in front of it that passes the light on. seen: how much of what lies behind the air still shows. */
export const cloudGlow = shader<'vec3'>(`
fn cloudGlow(v: vec3f, seen: f32, open: f32, flash: vec3f, toward: vec3f, cloud: texture_3d<f32>, cloudS: sampler) -> vec3f {
  let near = dot(v, toward) - 1.0;
  let wide = 0.03 + 0.4 * exp(near * 2.6);
  // The cloud's underside, some hundred metres up, in billows: light finds its way through the thin places.
  let up = max(v.y, 0.0) + 0.2;
  let at = vec3f(v.x / up, v.z / up, 0.0) * 0.07 + toward * 0.37;
  let puffs = textureSampleLevel(cloud, cloudS, at, 0.0).x * 0.55 + textureSampleLevel(cloud, cloudS, at * 2.3 + 0.3, 0.0).x * 0.3 + textureSampleLevel(cloud, cloudS, at * 5.9 + 0.6, 0.0).x * 0.15;
  let thin = smoothstep(0.34, 0.68, puffs);
  let body = wide * mix(0.2, 1.7, thin) + 1.5 * exp(near * 8.0) * thin * thin;
  // Flakes pass most light straight on, so the bright side of the sky comes through snow that hides everything else.
  let through = pow(seen, 0.3) * open;
  let inside = (1.0 - seen) * (0.025 + 0.12 * exp(near * 2.2) + 0.3 * exp(near * 7.0));
  return flash * (body * through * smoothstep(-0.12, 0.1, v.y) * 2.0 + inside);
}`);

/** What it throws on a surface: from its own side, and from the whole lit sky. */
export const stormLight = shader<'vec3'>(`
fn stormLight(n: vec3f, flash: vec3f, toward: vec3f, shade: f32) -> vec3f {
  if (flash.b <= 0.0) { return vec3f(0.0); }
  return flash * (max(0.0, dot(n, toward)) * 1.35 * shade + 0.05 + 0.05 * n.y);
}`);
