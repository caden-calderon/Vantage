import { HalfFloatType, LinearFilter, Node, NodeMaterial, NodeUpdateType, QuadMesh, RenderTarget, RendererUtils, Vector4, type NodeFrame, type PassNode, type TextureNode, type WebGPURenderer } from 'three/webgpu';
import { passTexture, sampler, screenCoordinate, texture, uniform } from 'three/tsl';
import { shader } from '../core/shader';
import { mist } from './breath';
import type { Optics } from './optics';
import { STAMP, Stamp } from './stamp';

/*
 * A consumer Hi8 camcorder of about 1996, link by link: glass, a small CCD with its shutter open all of a sixtieth, the camera's electronics, the tape, and a deck that puts it back on a screen.
 * Each frame of the page is one field: every other line of the picture. The other lines are what the last frame left, so whatever moves is combed and what holds still is whole.
 */

/** The picture is this wide, in degrees: 41 mm on a still camera. */
const ACROSS = 47;
/** Samples along a line, and lines in one field. */
const WIDE = 720, ROWS = 240;
/** Middle against corners: how much the wide end of the zoom bends the picture. */
const BARREL = 0.028;
/** How bright it is set against what eyes make of the same light, and what it takes for black. */
const SPEED = 1.38, FLOOR = 0.027;
/** Half the lens' opening in metres: how fast things go soft for each dioptre out of focus. */
const OPENING = 0.0014;
/** Light a cell of the chip holds before it is full, against white, before colours are told apart. */
const WELL = 1.7, SPILL = 4.2;
/** What leaks from a lamp into its whole column while the charge is moved out, and the light that is not worth mentioning. */
const LEAK = 0.005, FAINT = 3;
/** Black of the tape, as the screen shows it: never quite black, a little brown. */
const BLACK = [0.036, 0.035, 0.031];
/** Noise of the gain at night: grain in the brightness, clouds in the colour. */
const GRAIN = 0.046, CLOUDS = 0.035;
/** Samples the colour comes late, and how far it runs to either side. */
const LATE = 3.5, RUNS = 5.5;
/** Lines of a field in which the heads change over. */
const SWITCH = 3.6;

/** Degrees from top to bottom that the scene must be drawn at, on a page so many times as wide as tall. */
export const tallness = (aspect: number, times = 1) => (360 / Math.PI) * Math.atan((Math.tan((ACROSS * Math.PI) / 360) * Math.max(0.75, 1 / aspect)) / times);
/** Lines the scene is drawn at for the tape. It keeps 480 of them, and less than that of what lies along them: more is thrown away. */
export const DRAWN = 552;
/** How near a line must come to a whole number of pixels to be made just that. */
const NEAR = 0.06;
/** What a page so many pixels tall is made smaller by, so that lines of whole pixels do not come out more than the tape has: 16:10 screens would ask for 500. */
export const fitting = (tall: number): number => { const over = tall / (ROWS * 2) / Math.max(1, Math.round(tall / (ROWS * 2))); return over > 1 && over < 1 + NEAR ? 1 / over : 1; };

/** Three numbers from 0 to 1 for any place and time: good integers, or the noise would show stripes. */
const dice = shader<'vec3'>(`
fn dice(at: vec3f) -> vec3f {
  var v = vec3u(vec3i(floor(at)) + 40000) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v & vec3u(0xffffffu)) / 16777215.0;
}`);

/** How much of the page the picture takes, across and down: 4:3 of it, or all as `wide` goes to 1. Either way the middle stays where it is, for the scene is always drawn for the whole page. */
export const share = shader<'vec2'>('fn share(lens: vec2f, wide: f32) -> vec2f { return mix(min(vec2f(1.0), vec2f(4.0 / 3.0 * lens.y / lens.x, 0.75 * lens.x / lens.y)), vec2f(1.0), wide); }');

/** The camera's electronics: full cells, colours told apart badly, white balance, knee, gamma. */
const signal = shader<'vec3'>(`
fn signal(light: vec3f, white: vec2f) -> vec3f {
  // A full cell spills no further than its neighbours: past this a lamp mostly looks larger, and keeps some colour at its rim.
  let much = max(max(light.r, light.g), max(light.b, 1e-5)) / ${SPILL}; let lamp = light * select(1.0, pow(max(much, 1.0), -0.76), much > 1.0);
  // The filters over the cells let a good deal of each other's light through. So a red lamp fills the green and blue cells too, in the end.
  // Were it all so, every coloured bulb would come out white; they are what this tape was kept for, so two thirds of their colour is let past.
  let all = vec3f(dot(lamp, vec3f(0.9, 0.09, 0.01)), dot(lamp, vec3f(0.08, 0.85, 0.07)), dot(lamp, vec3f(0.03, 0.12, 0.85)));
  let cells = mix(min(all, vec3f(${WELL})), all / max(1.0, max(all.r, max(all.g, all.b)) / ${WELL}), 0.8);
  // Taken apart again, not all the way: at night the gain costs colour.
  var c = max(vec3f(dot(cells, vec3f(1.13, -0.12, -0.01)), dot(cells, vec3f(-0.09, 1.31, -0.22)), dot(cells, vec3f(-0.03, -0.14, 1.17))), vec3f(0.0));
  // The chip is half blind to blue, and gives it all the more noise.
  c = max(c * vec3f(1.04 * exp(white.x), 0.95, 0.5 * exp(white.y)) - vec3f(${FLOOR}, ${FLOOR}, ${0.8 * FLOOR}), vec3f(0.0));
  // The knee, again with most of the colour of what is far too bright.
  let top = max(c.r, max(c.g, c.b)); let knee = min(top, 0.66) + 0.3 * (1.0 - exp(-max(top - 0.66, 0.0) * 1.9));
  // Channel by channel an amber wall runs into lemon: its red is full while its green still climbs. So a lit wall keeps its colour through the knee, and only what is a lamp itself goes pale in its middle.
  c = mix(min(c, vec3f(0.66)) + 0.3 * (1.0 - exp(-max(c - 0.66, vec3f(0.0)) * 1.9)), c * knee / max(top, 1e-4), 0.9 * smoothstep(0.45, 0.95, top) * (1.0 - 0.45 * smoothstep(1.35, 1.9, top)));
  // What is brighter still goes to cream and not to a yellow blot: past full there is light in every cell.
  c = mix(c, vec3f(dot(c, vec3f(0.45, 0.45, 0.1))) * vec3f(1.13, 0.98, 0.76), 0.6 * smoothstep(1.0, 2.6, top));
  c = min(c * 1.09, vec3f(1.0));
  return select(1.099 * pow(max(c, vec3f(1e-5)), vec3f(0.45)) - 0.099, c * 4.5, c < vec3f(0.018));
}`);

/** Glass, chip and electronics: what the camera sends on for each cell of this field, and in alpha how much its cell runs over, in whites. */
const sense = shader(`
fn sense(pixel: vec2f, hdr: texture_2d<f32>, smp: sampler, halo: texture_2d<f32>, haze: texture_2d<f32>, columns: texture_2d<f32>, state: texture_2d<f32>, exposure: f32, odd: f32, frame: f32,
  eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, wide: f32, moved: vec3f, passes: vec3f, right0: vec3f, up0: vec3f, ahead0: vec3f, feet: vec3f, night: vec3f, t: f32,
  b0: vec4f, b1: vec4f, b2: vec4f, b3: vec4f, thickness: vec4f, dim: f32, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let size = vec2f(textureDimensions(hdr));
  let part = share(lens, wide);
  // How tall the picture is for its width: 0.75, or less when it is wide. The tape has as many samples a line as ever, only broader ones, as the 16:9 setting of such a camera did it.
  let tall = part.y * lens.y / (part.x * lens.x);
  let seen = textureLoad(state, vec2i(0, 0), 0).x;
  let focus = textureLoad(state, vec2i(2, 0), 0);
  var c = vec2f(pixel.x / ${WIDE}.0, (floor(pixel.y) * 2.0 + odd + 0.5) / ${ROWS * 2}.0) - 0.5;
  let r2 = dot(c * vec2f(1.0, tall), c * vec2f(1.0, tall)) / (0.25 + 0.25 * tall * tall);
  // Corners stay where they are, so nothing beyond the drawn frame is asked for. Focusing moves the glass, and the picture swells with it.
  c *= (1.0 - ${BARREL} * (1.0 - r2)) * (1.0 - 0.006 * clamp(focus.x - 0.1, 0.0, 4.0));
  let at = 0.5 + c * part;

  let q = vec2f(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  // The haze keeps distance too, at half the size: a quarter of the reading.
  let d = clamp(textureSampleLevel(haze, smp, at, 0.0).a, 0.05, 80.0);
  // Where this was in the frame when the shutter opened.
  // What passes over is written as 70 m off, and has moved meanwhile too. Its legs and antlers are thinner than the reading is fine, so the sky round them goes along.
  let p = v * d + moved + select(vec3f(0.0), passes * (d / 70.0), d > 69.4 && v.y > 0.25); let w = max(dot(p, ahead0), 0.05);
  let q0 = vec2f(dot(p, right0), dot(p, up0)) / w / lens;
  let smear = clamp(vec2f(q0.x * 0.5 + 0.5, 0.5 - q0.y * 0.5) - at, vec2f(-0.07), vec2f(0.07));

  // A cell sees a little more than its own place, and a line of a field two lines of the picture; out of focus, a disc.
  let disc = ${OPENING} * abs(1.0 / d - focus.x) / (2.0 * lens.y);
  let reach = sqrt(vec2f(1.1 / ${WIDE}.0, 1.25 / ${ROWS * 2}.0) * vec2f(1.1 / ${WIDE}.0, 1.25 / ${ROWS * 2}.0) + vec2f(disc * tall, disc) * vec2f(disc * tall, disc) + r2 * r2 * 1.2e-6) * part;
  let long = max(length(smear * size), length(reach * size) * 2.0);
  let blurred = length(reach * size) > 4.0;
  let taps = select(select(8, 16, long > 9.0), 32, long > 22.0 || blurred); let n = f32(taps);
  let jitter = fract(52.9829189 * fract(dot(pixel + 5.588238 * (frame % 8.0), vec2f(0.06711056, 0.00583715))));
  // A wide disc is turned from cell to cell, or a lamp out of focus would be a flower.
  let turn = select(0.6, jitter * 6.2832, blurred);
  var x = vec3f(0.0); var way = vec2f(cos(turn), sin(turn)); let step_ = 1.0 / n; let path = smear * step_;
  for (var i = 0; i < taps; i++) {
    x += textureSampleLevel(hdr, smp, at + way * sqrt((f32(i) + 0.5) * step_) * reach + path * (f32(i * 7 % taps) + jitter), 0.0).rgb;
    // On by the golden angle.
    way = vec2f(way.x * -0.73737 - way.y * 0.67549, way.x * 0.67549 + way.y * -0.73737);
  }
  x *= step_;

  if (d < 4.0) {
    let g = eye + v * d - feet;
    x *= 1.0 - 0.3 * exp(-dot(g.xz, g.xz) * 2.6) * (1.0 - smoothstep(0.1, 0.5, abs(g.y)));
  }
  let fog = mist(v, eye, night, b0, b1, b2, b3, thickness * 0.7, t, sodium, air3, mains, smooth_, cloud, cloudS);
  x = x * (1.0 - fog.a) + fog.rgb;
  // Old coatings: light strays over the whole picture, and most of it stays near the lamp.
  let stray = textureSampleLevel(halo, smp, at, 0.0).rgb * 0.3;
  x = (mix(x, stray, 0.12) + stray * 0.16) * ${SPEED} * dim * exposure * exp(seen) * (1.0 - 0.3 * r2);
  // What ran down this column while the last field was moved out: nearly white, whatever the lamp.
  let leak = textureLoad(columns, vec2i(i32(pixel.x), 0), 0).x * ${LEAK};
  return vec4f(signal(x + leak * vec3f(1.0, 0.86, 1.1), textureLoad(state, vec2i(1, 0), 0).xy), min(max(dot(x, vec3f(0.4, 0.4, 0.2)) - ${FAINT.toFixed(1)}, 0.0), 600.0));
}`, [share, signal, mist]);

/** What each column of the chip collects on its way out. */
const drain = shader(`
fn drain(pixel: vec2f, cells: texture_2d<f32>) -> vec4f {
  let x = i32(pixel.x);
  var sum = 0.0;
  for (var y = 0; y < ${ROWS}; y++) { sum += textureLoad(cells, vec2i(x, y), 0).a; }
  // Less than that never shows; only a lamp that fills some of the column does.
  return vec4f(max(sum / ${ROWS}.0 - 0.9, 0.0), 0.0, 0.0, 1.0);
}`);

/** Clouds of false colour: some twenty-four samples wide, a few lines tall, slower than the fields because the camera averages them. */
const clouds = shader<'vec2'>(`
fn clouds(at: vec2f, time: f32) -> vec2f {
  let g = at / vec2f(24.0, 4.5); let i = floor(g); let u = g - i; let f = u * u * (3.0 - 2.0 * u);
  let k = floor(time); let turn = time - k;
  var sum = vec2f(0.0);
  for (var j = 0; j < 4; j++) {
    let o = vec2f(f32(j & 1), f32(j >> 1));
    let w = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y);
    sum += w * mix(dice(vec3f(i + o, k)).xy, dice(vec3f(i + o, k + 1.0)).xy, turn);
  }
  return (sum - 0.5) / sqrt(1.0 - 1.9 * turn * (1.0 - turn));
}`, [dice]);

/** Tape: brightness of some 400 lines, colour of some 50, late, and all that comes off a tape with them. */
const record = shader(`
fn record(pixel: vec2f, cells: texture_2d<f32>, smp: sampler, state: texture_2d<f32>, odd: f32, frame: f32, age: f32, burnt: texture_2d<f32>, mark: vec4f, noted: f32) -> vec4f {
  let row = floor(pixel.y); let line = (row + 0.5) / ${ROWS}.0; let gain = exp(textureLoad(state, vec2i(0, 0), 0).x);
  let luck = dice(vec3f(row, odd + 7.0, frame));
  // Every line starts a hair early or late. In the last ones the other head takes over, and has not found its place yet.
  let last = clamp((row - ${(ROWS - SWITCH).toFixed(1)}) / ${SWITCH}, 0.0, 1.0);
  // For a third of a second after it is taken up the heads look for their track: the lines run out sideways, a band of noise climbs through the picture.
  let hunt = 1.0 - smoothstep(0.0, 0.38, age); let band = exp(-pow((line - 1.15 + age * 3.4) * 7.0, 2.0)) * step(age, 0.6);
  let torn = last * last * 46.0 + step(0.001, last) * (6.0 + 5.0 * luck.y) + hunt * hunt * (90.0 * sin(line * 9.0 + age * 40.0) + 60.0 * (luck.z - 0.5)) + band * 50.0 * (luck.y - 0.3);
  let x = pixel.x + (luck.x - 0.5) * 0.45 + torn + 0.7 * exp(-row * 0.5);
  let across = 1.0 / ${WIDE}.0;

  // Brightness: held to the band of the tape, then edges are drawn round again, and too much of it.
  var y = 0.0;
  var narrow = array<f32, 7>(-0.045, -0.13, 0.275, 0.8, 0.275, -0.13, -0.045);
  for (var i = 0; i < 7; i++) {
    let s = textureSampleLevel(cells, smp, vec2f((x + f32(i - 3) * 1.15) * across, line), 0.0).rgb;
    y += narrow[i] * dot(s, vec3f(0.299, 0.587, 0.114));
  }
  // Colour: next to nothing of it fits. It smears both ways, comes in behind the brightness, and is shared by two lines.
  var hue = vec2f(0.0); var total = 0.0;
  for (var i = -5; i <= 5; i++) {
    let o = f32(i) * 0.5; let w = exp(-0.5 * o * o);
    let s = textureSampleLevel(cells, smp, vec2f((x - ${LATE} + o * ${RUNS}) * across, (row + 0.5 - f32(abs(i) % 2)) / ${ROWS}.0), 0.0).rgb;
    let b = dot(s, vec3f(0.299, 0.587, 0.114));
    hue += w * vec2f(s.b - b, s.r - b); total += w;
  }
  hue *= 0.93 / total;
  // Where there is next to no light the camera gives up on colour before it gives up on the picture: a dark sky is grey, not olive.
  hue *= smoothstep(0.03, 0.17, y);
  // The higher the gain, the less colour it dares to show.
  hue *= mix(1.0, 0.5, smoothstep(1.4, 3.2, gain));
  // And what is dim must not lean to green, as blue snow does once its blue is turned down: a snowy wood is blue or grey, never teal. Real green, a bulb and its light, is strong and stays.
  let dim = 1.0 - smoothstep(0.3, 0.65, y); let faint = dim * (1.0 - smoothstep(0.45, 0.75, length(hue) / max(y, 0.02)));
  hue = vec2f(mix(hue.x, max(hue.x, -1.8 * max(hue.y, 0.0)), faint), mix(hue.y, max(hue.y, -0.42 * max(hue.x, 0.0)), select(faint, dim, hue.x > 0.0)));

  // Gain: grain as wide as the band allows, one line tall, and clouds of colour under it. Both live in the dark.
  let dark = 1.0 - smoothstep(0.02, 0.75, y); let g = pixel.x / 1.3; let f = fract(g);
  let grain = mix(dice(vec3f(floor(g), row, frame)).z, dice(vec3f(floor(g) + 1.0, row, frame)).z, f) - 0.5 + 0.55 * (dice(vec3f(floor(pixel.x / 3.6), row + 300.0, frame)).x - 0.5);
  y += grain * ${GRAIN} * 2.2 * (0.22 + 0.78 * dark) * sqrt(gain);
  hue += clouds(vec2f(pixel.x, row + odd * 0.5), frame / 5.0 + odd * 0.1) * vec2f(0.8, 1.0) * ${CLOUDS} * 1.6 * (0.2 + 0.8 * dark) * (0.35 + 0.65 * smoothstep(0.03, 0.2, y)) * sqrt(gain);

  // A speck of the tape's coat is missing, twice a minute or so: part of one line is torn to white and grey.
  let gone = dice(vec3f(11.0, 5.0, floor(frame)));
  if (gone.x < 0.0006 && row == floor(gone.y * ${ROWS}.0)) {
    let u = (pixel.x / ${WIDE}.0 - gone.z * 0.8) / 0.13;
    if (u > 0.0 && u < 1.0) { y = mix(0.85, 0.35 + 0.4 * luck.z, smoothstep(0.0, 0.2, u)); hue *= 0.2; }
  }
  if (band + hunt > 0.02) { y = mix(y, 0.15 + 0.8 * step(0.55, dice(vec3f(floor(pixel.x / 5.0), row, frame + 31.0)).x), clamp(band * 0.8 + hunt * 0.25, 0.0, 0.9)); hue *= 1.0 - clamp(band + hunt, 0.0, 1.0); }
  // The date goes on the tape with everything else, and off again after a while.
  let write = max((1.0 - smoothstep(9.0, 9.3, age)) * step(0.7, age), noted);
  if (write > 0.0) {
    let at = (vec2f(x, row) - mark.xy) / mark.zw;
    if (at.x > 0.0 && at.x < 1.0 && at.y > 0.0 && at.y < 1.0) {
      let ink = textureSampleLevel(burnt, smp, at, 0.0).r; let dark_ = smoothstep(0.2, 0.5, ink) * write; let light_ = smoothstep(0.6, 0.95, ink) * write;
      y = mix(mix(y, y * 0.35, dark_), 0.86, light_); hue *= 1.0 - light_;
    }
  }
  if (last > 0.0) { y = y * 0.8 + 0.2 * (dice(vec3f(floor(pixel.x / 2.0), row, frame + 9.0)).y - 0.3) * (0.4 + last); hue *= 0.5; }
  y = max(y, 0.0);
  var c = vec3f(y + hue.y, y - 0.194 * hue.x - 0.509 * hue.y, y + hue.x);
  c = vec3f(${BLACK.join(', ')}) + c * (1.0 - ${BLACK[1]});
  // The ends of a line ramp up and down.
  c *= smoothstep(0.5, 5.0, pixel.x) * (1.0 - smoothstep(${WIDE}.0 - 4.0, ${WIDE}.0 - 0.5, pixel.x));
  return vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0);
}`, [dice, clouds]);

/** Both fields woven, in the middle of the page. Beside it there is nothing. */
export const play = shader<'vec3'>(`
fn play(uv: vec2f, whole: vec2f, lens: vec2f, wide: f32, even: texture_2d<f32>, uneven: texture_2d<f32>, tape: sampler) -> vec3f {
  let part = share(lens, wide); var p = (uv - 0.5) / part + 0.5; let tall = whole.y * part.y;
  if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0) { return vec3f(0.0); }
  // The dark ends of the lines lie beyond the edge of a screen that is all picture.
  p.x = 0.5 + (p.x - 0.5) * (1.0 - 0.016 * wide);
  // On most pages a line comes close to a whole number of pixels: then it is made just that, or the combing would beat. Never more lines than there are, or the first would be drawn out over the top.
  let near_ = max(1.0, round(tall / ${ROWS * 2}.0)); let over = tall / ${ROWS * 2}.0 / near_; let fits = over > ${1 - NEAR} && over < 1.001;
  let lines = select(${ROWS * 2}.0, tall / near_, fits);
  // Seen as screens show it, each line running a little into the next.
  let l = p.y * lines + ${ROWS * 2}.0 - lines - 0.5; let k = floor(l); let f = l - k; let mixed = smoothstep(0.12, 0.88, f);
  let one = vec2f(p.x, (floor(k * 0.5) + 0.5) / ${ROWS}.0); let two = vec2f(p.x, (floor((k + 1.0) * 0.5) + 0.5) / ${ROWS}.0);
  let first = (i32(k) & 1) == 0;
  let a = select(textureSampleLevel(uneven, tape, one, 0.0).rgb, textureSampleLevel(even, tape, one, 0.0).rgb, first);
  let b = select(textureSampleLevel(even, tape, two, 0.0).rgb, textureSampleLevel(uneven, tape, two, 0.0).rgb, first);
  return mix(a, b, mixed);
}`, [share]);

type Inputs = Record<string, unknown>;

/** Turns the finished light of each frame into one field on tape. Asking for `fields` in a shader does it first; with your own eyes it does nothing. */
export class Camcorder extends Node {
  static get type(): string { return 'Camcorder'; }
  private cells = new RenderTarget(WIDE, ROWS, { type: HalfFloatType, depthBuffer: false, minFilter: LinearFilter, magFilter: LinearFilter });
  private columns = new RenderTarget(WIDE, 1, { type: HalfFloatType, depthBuffer: false, minFilter: LinearFilter, magFilter: LinearFilter });
  private fields = [0, 1].map(() => new RenderTarget(WIDE, ROWS, { depthBuffer: false, minFilter: LinearFilter, magFilter: LinearFilter }));
  private odd = uniform(0);
  private count = uniform(0);
  readonly burnt = new Stamp();
  /** Where the date stands on the tape, in samples and lines of a field: its corner, and how wide and tall. */
  readonly mark = uniform(new Vector4(WIDE - STAMP.wide - 6, ROWS - STAMP.tall - 14, STAMP.wide, STAMP.tall));
  private chain: [QuadMesh, () => RenderTarget][];
  /** Once at the start whatever the look, or its shaders would be built in the middle of a walk. */
  private warm = false;

  /** `light` is everything `sense` asks for but what the camera knows itself; `after` must have been drawn before. */
  constructor(private optics: Optics, private after: Node, light: Inputs) {
    super('vec4');
    this.updateBeforeType = NodeUpdateType.FRAME;
    const quad = (fragment: unknown) => { const m = new NodeMaterial(); m.fragmentNode = fragment as never; return new QuadMesh(m); };
    const cells = texture(this.cells.texture), columns = texture(this.columns.texture), pixel = screenCoordinate.xy, { odd, count: frame } = this, o = optics;
    this.chain = [
      [quad(sense({ pixel, columns, odd, frame, state: o.state, moved: o.moved, right0: o.right, up0: o.up, ahead0: o.ahead, feet: o.feet, wide: o.wide, dim: o.zoom.dim, ...light })), () => this.cells],
      [quad(drain({ pixel, cells })), () => this.columns],
      [quad(record({ pixel, cells, smp: sampler(cells), state: o.state, odd, frame, age: o.age, burnt: texture(this.burnt.texture), mark: this.mark, noted: this.burnt.shown })), () => this.fields[this.odd.value]],
    ];
    // Read as a pass is, so that whoever reads them has them drawn first.
    const [even, uneven] = this.fields.map((f) => passTexture(this as unknown as PassNode, f.texture)) as unknown as TextureNode[];
    this.tape = { even, uneven, tape: sampler(even) };
  }

  /** What `play` needs besides the place. */
  readonly tape: { even: TextureNode; uneven: TextureNode; tape: unknown };

  /** The field that was written last. */
  get last() { return this.fields[this.odd.value].texture; }

  override setup(): Node { return this.tape.even as unknown as Node; }

  override updateBefore(frame: NodeFrame): undefined {
    frame.updateBeforeNode(this.after);
    const { optics } = this, on = optics.look.value > 0.5;
    if (!on && this.warm) return;
    // After a cut there is no last field, so both are made of the same moment.
    if (optics.cut || !this.warm) this.count.value = this.odd.value = 0;
    const renderer = frame.renderer as unknown as WebGPURenderer, state = RendererUtils.resetRendererState(renderer, {} as never);
    for (let i = optics.cut || !this.warm ? 2 : 1; i > 0; i--) {
      this.odd.value = 1 - this.odd.value;
      this.count.value = (this.count.value + 1) % 60000;
      for (const [quad, into] of this.chain) { renderer.setRenderTarget(into()); quad.render(renderer); }
    }
    RendererUtils.restoreRendererState(renderer, state);
    this.warm = true;
  }

  override dispose(): void {
    super.dispose();
    this.burnt.dispose();
    for (const t of [this.cells, this.columns, ...this.fields]) t.dispose();
    for (const [quad] of this.chain) (quad.material as NodeMaterial).dispose();
  }
}
