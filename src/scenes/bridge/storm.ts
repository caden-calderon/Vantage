import { Color, Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { seeded } from '../../core/random';
import { shader } from '../../core/shader';
import { CLOUD, type Heat, LOST } from './bolt';
import { LAKE_Y } from './layout';

/** One swell of light: when it begins, how strong it is, how fast it comes and goes, and in which of three places in the cloud. */
interface Swell { at: number; strength: number; rise: number; fall: number; cell: number }
/** One stroke down the channel. */
interface Stroke { at: number; strength: number }

/** The strongest flash inside the clouds against the scene's other light, and the closest strike's. */
const BRIGHT = 0.24, CLOSE = 0.34;
/** Metres a second through cold air. */
const SOUND = 325;
/** Seconds from one flash of lightning to the next, when they come by themselves; and the least there are between any two. */
const APART: [number, number] = [90, 260], REST = 2.5;
/** Nearest it comes to the walker, and to the middle of the bridge, metres. */
const NEAREST = 58, CLEAR = 36;
/** Metres off: close enough to see where it hits, dimly made out, and only a glow in the cloud. */
const RANGES: [number, number][] = [[NEAREST, 150], [170, 420], [650, 4200]];
/** How often each comes by itself. */
const SELDOM = [0.15, 0.34];

const swell = (t: number, rise: number, fall: number) => (t <= 0 ? 0 : (1 - Math.exp(-t / rise)) ** 2 * Math.exp(-t / fall));

/**
 * Lightning, from a glow in the snow clouds kilometres off to a strike on the ice beside the bridge. How far off it is decides
 * everything: what is seen of it, what it lights and from where, and when it is heard and how. The whole picture brightens once for each,
 * softly enough to be light and not a fault, and what flickers in it are small dips; with reduced motion it is one slow dim swell.
 */
export class Storm implements Heat {
  /** Its light here now. Black almost always, and then it costs nothing. */
  readonly flash = uniform(new Color(0, 0, 0));
  /** Unit vector toward it. */
  readonly toward = uniform(new Vector3(0, 0.5, -1));
  /** Where the light comes from, and how far off that was when it began. */
  readonly source = uniform(new Vector4(0, 500, -800, 1000));
  /** Three places in the cloud lit from within: which way each lies, and how strong it is against `flash`. */
  readonly cells = [0, 1, 2].map(() => uniform(new Vector4(0, 1, 0, 0)));
  readonly hot = uniform(new Vector4(0, 0, 0, 9));
  readonly cast = uniform(new Vector4(0, 0, 99, 0));
  /** Comes by itself now and then. */
  on = false;
  /** Every one at this distance in metres, for trying it out; 0: as they come. */
  fixed = 0;
  /** Called when its sound arrives: how far off it was in metres, where in radians (0 is -z, right is positive), how strong. */
  onThunder: (distance: number, bearing: number, power: number) => void = () => {};
  /** A channel near enough to be seen: which one, where its foot is, how far off. */
  onChannel: (seed: number, foot: Vector3, distance: number) => void = () => {};
  /** Where it comes from is known and its light is a moment away: time to draw the shade it will throw. */
  gathering = true;
  readonly base = new Vector3(0.6, 0.5, -0.6).normalize();
  private asked: { facing?: number; distance?: number } | null = null;
  private swells: Swell[] = [];
  private strokes: Stroke[] = [];
  private age = 99;
  private full = BRIGHT;
  private lead = 0.1;
  private channel = false;
  private heard: { left: number; distance: number; bearing: number; power: number }[] = [];
  private wait = 45;
  private bag: number[] = [2, 0, 1];
  private rand = seeded(Math.floor(Math.random() * 1e9));

  /** `eye`: where the walker's eyes are. */
  constructor(private eye: Vector3, private gentle = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches) {}

  /** `seed` repeats a certain one. `facing` is where the eye looks, radians: by hand it comes somewhere in view. `distance` in metres, or as it comes. */
  strike(seed?: number, facing?: number, distance?: number): void {
    if (this.age < REST && seed === undefined) return;
    if (seed !== undefined) this.rand = seeded(seed);
    this.asked = { facing, distance };
    // No second one in the moment before this one is worked out.
    this.age = 0;
  }

  /** How far off the next one is: by hand each range comes up once in three, so a close one is never long in coming. */
  private far(byHand: boolean): number {
    const r = this.rand, u = r();
    let range = u < SELDOM[0] ? 0 : u < SELDOM[1] ? 1 : 2;
    if (byHand) range = this.bag.shift()!;
    // Nobody who asked for less motion is startled by it.
    else if (this.gentle) range = 2;
    if (!this.bag.length) { this.bag = [0, 1, 2]; for (let i = 2; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [this.bag[i], this.bag[j]] = [this.bag[j], this.bag[i]]; } }
    const [a, b] = RANGES[range];
    return a * (b / a) ** r();
  }

  private begin(facing?: number, wanted?: number): void {
    const r = this.rand, distance = Math.max(NEAREST, wanted || this.fixed || this.far(facing !== undefined)), near = Math.max(0, 1 - distance / 4100), side = r() < 0.5 ? -1 : 1;
    this.channel = distance < LOST;
    // Over the lake to either side, seldom straight along the bridge: from there it throws the railing's shade across the deck.
    let bearing = facing === undefined ? side * (0.5 + 1.9 * r()) : facing + side * (this.channel ? 0.12 + 0.45 * r() : 0.35 + 0.4 * r());
    // Never on the bridge or close beside it: turned away from it as far as it takes, the short way.
    const least = Math.min(1.5, Math.asin(Math.min(1, (CLEAR + Math.abs(this.eye.x)) / distance))), off = Math.atan2(Math.sin(bearing), Math.cos(bearing)), along = Math.abs(off) > Math.PI / 2 ? Math.PI - Math.abs(off) : Math.abs(off);
    if (along < least) bearing = Math.sign(off || side) * (Math.abs(off) > Math.PI / 2 ? Math.PI - least : least);
    const x = Math.sin(bearing), z = -Math.cos(bearing);

    // Seen from anywhere, a channel from the ground to the cloud sends the middle of its light from about as high as half the way to it.
    const high = this.channel ? Math.atan(0.5) : 0.3 + 0.22 * r() + 0.16 * near, flat = Math.cos(high), away = this.channel ? distance / flat : 1000;
    this.base.set(x * flat, Math.sin(high), z * flat);
    this.toward.value.copy(this.base);
    this.source.value.set(this.eye.x + this.base.x * away, this.eye.y + this.base.y * away, this.eye.z + this.base.z * away, away);
    // The cloud over the channel, or along what winds through it unseen.
    // Far off, under so low a ceiling, it lies not much above the horizon.
    const over = this.channel ? Math.atan(CLOUD / distance) : 0.17 + 0.2 * near ** 2 + 0.08 * r();
    this.cells.forEach((c, i) => {
      const a = bearing + (i ? (i === 1 ? -1 : 1) * (0.3 + 0.4 * r()) * (this.channel ? 0.6 : 1) : 0), h = Math.min(1.5, over + (i ? (r() - 0.4) * 0.2 : 0));
      c.value.set(Math.sin(a) * Math.cos(h), Math.sin(h), -Math.cos(a) * Math.cos(h), 0);
    });

    const power = this.channel ? 1 : 0.55 + 0.45 * near;
    this.full = this.channel ? BRIGHT + (CLOSE - BRIGHT) * Math.min(1, NEAREST / distance) ** 0.6 : BRIGHT * power;
    this.swells = []; this.strokes = [];
    this.lead = this.channel ? 0.07 : 0.1;
    if (this.gentle) { this.swells.push({ at: 0.1, strength: 0.4, rise: 0.35, fall: 0.9, cell: 0 }); this.strokes.push({ at: 0.1, strength: 0.12 }); }
    else if (this.channel) {
      // One flash: the first stroke, and one or two more down the same way before its light is gone.
      let at = this.lead;
      this.swells.push({ at, strength: 1.12, rise: 0.012, fall: 0.27, cell: 0 });
      this.strokes.push({ at, strength: 1 });
      for (let i = 0, more = 1 + Math.floor(1.75 * r()); i < more; i++) {
        at += 0.075 + 0.075 * r();
        this.strokes.push({ at, strength: (0.5 + 0.35 * r()) * 0.85 ** i });
        this.swells.push({ at, strength: 0.27 * 0.8 ** i, rise: 0.012, fall: 0.22, cell: i ? 2 : 1 });
      }
    } else {
      // Inside the cloud it runs about: one place lights the next, and the light never quite goes out between.
      let at = this.lead, cell = 1 + Math.floor(2 * r());
      this.swells.push({ at, strength: 0.4 + 0.2 * r(), rise: 0.04, fall: 0.2, cell });
      at += 0.09 + 0.1 * r();
      this.swells.push({ at, strength: 0.85, rise: 0.03, fall: 0.2 + 0.08 * r(), cell: 0 });
      for (let i = 0, more = 1 + Math.floor(2.6 * r()); i < more; i++) { at += 0.11 + 0.1 * r(); cell = (cell + 1) % 3; this.swells.push({ at, strength: (0.2 + 0.2 * r()) * 0.85 ** i, rise: 0.035, fall: 0.16 + 0.14 * r(), cell }); }
    }
    this.heard.push({ left: this.lead + distance / SOUND, distance, bearing, power });
    this.gathering = true;
    if (!this.channel) return;
    const foot = new Vector3(this.eye.x + x * distance, LAKE_Y, this.eye.z + z * distance);
    this.onChannel(Math.floor(r() * 1e9), foot, distance);
    this.cast.value.set(0, 0, 0, distance < 260 && Math.abs(foot.x) < 112 ? 1 : 0);
  }

  /** The world was moved under the walker. */
  shift(z: number): void { this.source.value.z += z; }

  /** `calm`: no weather for it here. `lit`: how bright this place is, 0 to 1; eyes used to the dark are spared the full force. */
  update(dt: number, calm = false, lit = 1): void {
    if (this.on && !calm && (this.wait -= dt) < 0) { this.wait = APART[0] + (APART[1] - APART[0]) * this.rand(); this.strike(); }
    if (this.asked) { const { facing, distance } = this.asked; this.asked = null; this.begin(facing, distance); }
    for (const h of this.heard) if ((h.left -= dt) <= 0) this.onThunder(h.distance, h.bearing, h.power);
    this.heard = this.heard.filter((h) => h.left > 0);
    if (this.age > 8) return;
    const t = (this.age += dt), parts = [0, 0, 0];
    for (const s of this.swells) parts[s.cell] += s.strength * swell(t - s.at, s.rise, s.fall);
    let sum = parts[0] + parts[1] + parts[2];
    const ends = sum < 0.004 && t > 0.5;
    if (ends) sum = 0;
    this.cells.forEach((c, i) => { c.value.w = sum ? (parts[i] / sum) * (this.channel ? 0.16 : 1) : 0; });
    const dim = 0.6 + 0.4 * lit, light = sum * dim * this.full;
    // Snow takes the blue out of it with distance, but it stays far colder than any lamp here.
    this.flash.value.setRGB(0.7 * light, 0.8 * light, 1.0 * light);
    if (!this.channel) { this.hot.value.set(0, 0, 0, 9); this.cast.value.x = 0; return; }

    // The channel is far quicker than what it lights: a spike for each stroke, over a current that goes on for a while and wavers.
    let main = 0;
    for (const s of this.strokes) {
      const u = t - s.at;
      if (u > 0) main += s.strength * (this.gentle ? swell(u, 0.35, 0.5) : (1 - Math.exp(-u / 0.003)) * (0.8 * Math.exp(-u / 0.026) + 0.2 * Math.exp(-u / 0.15) * (1 + 0.25 * Math.sin(u * 95))));
    }
    const first = t - this.lead, last = t - this.strokes[this.strokes.length - 1].at;
    const cool = this.gentle ? 0 : Math.min(1, Math.max(0, (last - 0.1) / 0.4));
    // Only the first stroke fills the branches.
    this.hot.value.set(main < 2e-5 ? 0 : main * dim, first > 0 && first < 0.7 ? main * Math.exp(-first / 0.06) * dim : 0, cool, this.gentle || first > 0 ? 9 : 1.02 * Math.max(0, t / this.lead) ** 0.8);
    const c = this.cast.value;
    c.x = sum * dim; c.z = Math.max(0, first);
    c.y = first > 0 && !this.gentle ? Math.min(1, first / 0.05) * (0.75 * Math.exp(-first / 0.5) + 0.25 * Math.exp(-first / 1.6)) : 0;
  }

  get lit() { return { flash: this.flash, toward: this.toward, source: this.source }; }
  get glows() { return { cell0: this.cells[0], cell1: this.cells[1], cell2: this.cells[2] }; }
}

/** The cloud along v, lit from within, and the falling snow in front of it that passes the light on. seen: how much of what lies behind the air still shows. */
export const cloudGlow = shader<'vec3'>(`
fn cloudGlow(v: vec3f, seen: f32, open: f32, flash: vec3f, cell0: vec4f, cell1: vec4f, cell2: vec4f, cloud: texture_3d<f32>, cloudS: sampler) -> vec3f {
  // The cloud's underside, some hundred metres up, in billows: light finds its way through the thin places.
  let up = max(v.y, 0.0) + 0.2;
  let at = vec3f(v.x / up, v.z / up, 0.0) * 0.07 + cell0.xyz * 0.37;
  let puffs = textureSampleLevel(cloud, cloudS, at, 0.0).x * 0.55 + textureSampleLevel(cloud, cloudS, at * 2.3 + 0.3, 0.0).x * 0.3 + textureSampleLevel(cloud, cloudS, at * 5.9 + 0.6, 0.0).x * 0.15;
  let thin = smoothstep(0.34, 0.68, puffs);
  let near = vec3f(dot(v, cell0.xyz), dot(v, cell1.xyz), dot(v, cell2.xyz)) - 1.0;
  let share = vec3f(cell0.w, cell1.w, cell2.w);
  let wide = dot(share, 0.03 + 0.26 * exp(near * 3.4));
  let body = wide * mix(0.12, 1.8, thin) + dot(share, exp(near * 12.0)) * (0.25 + 2.2 * thin * thin);
  // Flakes pass most light straight on, so the bright side of the sky comes through snow that hides everything else.
  let through = pow(seen, 0.3) * open;
  let inside = (1.0 - seen) * (0.025 + dot(share, 0.12 * exp(near * 2.2) + 0.3 * exp(near * 7.0)));
  return flash * (body * through * smoothstep(-0.12, 0.1, v.y) * 2.0 + inside);
}`);

/** What it throws on a surface: from its own side, stronger the nearer it is to where the light comes from, and from the whole lit sky. */
export const stormLight = shader<'vec3'>(`
fn stormLight(p: vec3f, n: vec3f, flash: vec3f, source: vec4f, shade: f32) -> vec3f {
  if (flash.b <= 0.0) { return vec3f(0.0); }
  let to = source.xyz - p; let r = length(to);
  let near = min(source.w / r * exp(0.012 * (source.w - r)), 2.5);
  return flash * (max(0.0, dot(n, to / r)) * 1.35 * shade * near + 0.05 + 0.05 * n.y);
}`);
