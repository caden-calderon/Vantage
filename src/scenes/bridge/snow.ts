import {
  AddEquation, BufferAttribute, CustomBlending, DoubleSide, InstancedBufferGeometry, Mesh, NodeMaterial,
  type Node, OneFactor, OneMinusSrcAlphaFactor, Scene, type Texture,
} from 'three/webgpu';
import { Fn, cameraProjectionMatrix, cameraViewMatrix, instanceIndex, positionGeometry, sampler, texture, varyingProperty } from 'three/tsl';
import { shader } from '../../core/shader';
import { HALF_WIDTH, RAIL_TOP } from './layout';
import { airLight, deckH } from './light';
import type { View } from './view';
import { curtains, swirl } from './weather';

/**
 * Three depths of snow, far to near so near flakes cover far ones: the side of the box each repeats in (metres, divides
 * WRAP), how far out it is seen, smallest and largest flake across, and its share of all flakes. Small flakes are only
 * drawn close by; at a distance they are part of the haze.
 */
const DEPTHS = [
  { box: 30, reach: 19.5, size: [0.006, 0.016], share: 0.46 },
  { box: 15, reach: 9.7, size: [0.0036, 0.014], share: 0.46 },
  { box: 6.25, reach: 4.05, size: [0.0022, 0.012], share: 0.08 },
];
const BUNDLE = 64;
const list = (f: (d: (typeof DEPTHS)[number]) => number) => `array<f32, 3>(${DEPTHS.map((d) => f(d).toFixed(4)).join(', ')})`;

/** Falling snow: a pure function of time, so any moment can be drawn again. `scene` is drawn in its own pass, over the solids. */
export class Snowfall {
  readonly scene = new Scene();
  private owned: { dispose(): void }[] = [];

  constructor(count: number, v: View & { clear: Node<'float'> }, clumps: Texture, cloud: Node) {
    // Drawn in bundles, and each flake's random numbers come from its index: far quicker than four corners per instance.
    const g = new InstancedBufferGeometry(), corners = new Float32Array(BUNDLE * 12), index = new Uint16Array(BUNDLE * 6);
    for (let i = 0; i < BUNDLE; i++) {
      corners.set([-1, -1, i, 1, -1, i, -1, 1, i, 1, 1, i], i * 12);
      index.set([0, 1, 2, 2, 1, 3].map((k) => i * 4 + k), i * 6);
    }
    g.setAttribute('position', new BufferAttribute(corners, 3));
    g.setIndex(new BufferAttribute(index, 1));
    g.instanceCount = Math.ceil(count / BUNDLE);
    const ends = DEPTHS.map((_, i) => Math.round(count * DEPTHS.slice(0, i + 1).reduce((sum, d) => sum + d.share, 0)));

    // Each flake has a fixed home in the moving air, repeated every box. The box hangs in front of the eye, where it is
    // seen, and flakes fade by their distance alone, so walking and turning never make one appear.
    const flake = shader<'mat4'>(`
fn flake(bundle: u32, corner: vec3f, eye: vec3f, ahead: vec3f, drift: vec3f, gale: vec3f, walk: vec3f, t: f32, air: vec3f, view: mat4x4f, proj: mat4x4f, screen: vec2f, cloud: texture_3d<f32>, cloudS: sampler) -> mat4x4f {
  let nothing = mat4x4f(vec4f(0.0, 0.0, 2.0, 1.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  let id = bundle * ${BUNDLE}u + u32(corner.z + 0.5);
  if (id >= ${count}u) { return nothing; }
  let layer = select(select(0, 1, id >= ${ends[0]}u), 2, id >= ${ends[1]}u);
  var h = vec4u(id, id ^ 0x9e3779b9u, id + 0x7f4a7c15u, id * 3u) * 1664525u + 1013904223u;
  h += h.yzxy * h.wxyz; h ^= h >> vec4u(16u); h += h.yzxy * h.wxyz;
  let seed = vec4f(h >> vec4u(8u)) / 16777216.0;
  var boxes = ${list((d) => d.box)}; var reaches = ${list((d) => d.reach)};
  var least = ${list((d) => d.size[0])}; var most = ${list((d) => d.size[1])};
  let box = boxes[layer]; let reach = reaches[layer];
  let r1 = fract(seed.w * 37.0); let r2 = fract(seed.z * 91.7); let r3 = fract(seed.x * 57.3); let r4 = fract(seed.y * 73.1);
  // Big flakes are rare, and fall a little faster.
  let across = mix(least[layer], most[layer], r2 * r2 * r2);
  let pace = vec3f(0.8 + 0.4 * r1, 0.78 + 0.25 * r3 + 22.0 * across, 0.8 + 0.4 * r1);
  let turn = seed.xyz * 6.2831853; let beat = vec3f(1.7, 2.3, 1.9) + 2.6 * vec3f(r3, r4, r1);
  let sway = vec3f(0.11, 0.05, 0.11) * (0.4 + r4);
  // Less the push the air gives near the eye, so the box surrounds where its flakes really end up.
  var centre = eye + ahead * reach * 0.64;
  if (layer == 2) { centre -= swirl(eye, t); }
  let home = seed.xyz * box + drift * pace;
  let base = centre + (fract((home - centre) / box + 0.5) - 0.5) * box;
  let shutter = 0.0125 * mix(0.4, 1.0, smoothstep(0.4, 5.0, length(base - eye)));
  let rough = proj * view * vec4f(base, 1.0);
  if (rough.w < -0.8 || abs(rough.x) > rough.w + 2.4 || abs(rough.y) > rough.w + 2.8) { return nothing; }
  let at = base + swirl(base, t) + sway * sin(t * beat + turn);
  let moved = gale * pace * shutter;
  let was = base - moved + swirl(base - moved, t - shutter) + sway * sin((t - shutter) * beat + turn);
  let a = proj * view * vec4f(at, 1.0);
  // Where it was when the shutter opened, as seen from where the eye was then.
  let b = proj * view * vec4f(was + walk * shutter, 1.0);
  let to = at - eye; let d = length(to);
  if (a.w < 0.16 || b.w < 0.1 || d > reach || abs(a.x) > a.w * 1.15 + 0.1 || abs(a.y) > a.w * 1.15 + 0.1) { return nothing; }

  let rel = abs(base - centre) / box;
  var there = (1.0 - smoothstep(0.7, 1.0, d / reach)) * (1.0 - smoothstep(0.42, 0.5, max(rel.x, max(rel.y, rel.z)))) * smoothstep(0.25, 0.9, d);
  there *= smoothstep(-0.12, 0.12, curtains(base, drift, d, cloud, cloudS) * 0.8 - fract(seed.w * 7.31));
  // Sheltered air behind each railing: only some of the snow gets there.
  let y = at.y - deckH(at.z);
  let shelter = exp(-max(0.0, ${HALF_WIDTH.toFixed(2)} - abs(at.x)) * 0.9) * step(abs(at.x), ${HALF_WIDTH.toFixed(2)}) * (1.0 - smoothstep(${(RAIL_TOP * 0.6).toFixed(2)}, ${(RAIL_TOP * 1.5).toFixed(2)}, y));
  there *= 1.0 - shelter * smoothstep(0.25, 0.35, r3);
  if (there < 0.004) { return nothing; }

  let scale = proj[1][1] * screen.y;
  let real = 0.5 * across * scale / a.w;
  let blur = 0.006 * max(0.0, 1.0 / d - 0.5) * scale;
  let r = max(real * 1.2, 1.15) + blur;
  let pa = a.xy / a.w * screen; let pb = b.xy / b.w * screen;
  let travel = pa - pb; let long = length(travel);
  let dir = select(vec2f(0.0, 1.0), travel / max(long, 1e-4), long > 1e-3);
  let half = 0.5 * long / r;
  let p = 0.5 * (pa + pb) + dir * corner.y * r * (1.0 + half) + vec2f(-dir.y, dir.x) * corner.x * r;

  // Facets catch the lamps now and then as it tumbles.
  // Only far enough off to be a sparkle: up close the same thing is a flash in the face.
  let sparkle = smoothstep(1.6, 4.5, d);
  let glint = 0.28 + mix(0.35, 1.5, sparkle) * r4 * r4 * r4 + 2.2 * pow(max(0.0, sin(t * (4.0 + 9.0 * r1) + turn.x)), 10.0) * r3 * sparkle;
  let light = airLight(at, to / d, air * vec3f(1.0, 0.75, 0.6)) * glint;
  // A little kinder to small ones than their area, as a camera's sharpening is.
  // Near the lens a flake is a soft ghost, there for a frame or two.
  let ghost = mix(0.5, 1.0, smoothstep(0.5, 2.2, d));
  let cover = min(1.0, 1.7 * pow(real / r, 1.5)) * there * ghost * exp(-air.x * d);
  return mat4x4f(vec4f(p / screen, 0.0, 1.0), vec4f(light, cover, d, r), vec4f(corner.x, corner.y * (1.0 + half), half, seed.y), vec4f(blur / r, 0.0, 0.0, 0.0));
}`, [airLight, curtains, deckH, swirl]);

    const lit = varyingProperty('vec4', 'vFlakeLit'), shape = varyingProperty('vec4', 'vFlakeShape'), soft = varyingProperty('float', 'vFlakeSoft');
    const m = new NodeMaterial();
    m.vertexNode = Fn(() => {
      const f = flake({
        bundle: instanceIndex, corner: positionGeometry, eye: v.eye, ahead: v.ahead, drift: v.drift, gale: v.gale, walk: v.walk, t: v.time, air: v.air,
        view: cameraViewMatrix, proj: cameraProjectionMatrix, screen: v.pixels, cloud, cloudS: sampler(cloud as never),
      }).toVar() as unknown as { element(i: number): Node<'vec4'> };
      lit.assign(f.element(1));
      shape.assign(f.element(2));
      soft.assign(f.element(3).x);
      return f.element(0);
    })() as never;
    const art = texture(clumps);
    m.fragmentNode = shader(`
fn drawFlake(lit: vec4f, shape: vec4f, soft: f32, lamp: vec3f, power: f32, clear: f32, snow: vec4f, art: texture_2d<f32>, artS: sampler) -> vec4f {
  let behind = -log(max(clear, 0.0001)) / 0.02;
  if (lit.z > behind + 0.05) { return vec4f(0.0); }
  let half = shape.z; let r = lit.w;
  // A smear: what a flake too small or too fast to make out leaves behind.
  let e = max(0.0, abs(shape.y) - half);
  // Lopsided and uneven along its length, never a clean capsule.
  let odd = shape.w * 61.0; let rough = smoothstep(1.4, 3.0, r) * (1.0 - soft);
  let side = shape.x * (1.0 + rough * (0.42 + 0.3 * sin(shape.y * 2.3 + odd) + 0.22 * sin(shape.y * 5.1 - odd * 1.7))) + rough * 0.24 * sin(shape.y * 1.7 + odd * 2.3);
  let edge = max(0.0, 1.0 - side * side - e * e);
  let along = shape.y / (1.0 + half);
  let taper = max(0.0, 1.0 - 0.45 * abs(along) - 0.4 * rough * along * sin(odd * 3.1)) * (1.0 + 0.3 * rough * sin(shape.y * 3.3 + odd * 1.3));
  let smear = edge * edge * taper * 1.5 / (1.0 + 1.27 * half);
  // Its own ragged shape, turning while the shutter is open.
  let detail = smoothstep(1.7, 3.2, r) * (1.0 - smoothstep(1.6, 3.4, half)) * (1.0 - smoothstep(0.75, 0.97, soft));
  var a = smear;
  if (detail > 0.0) {
    let pick = floor(shape.w * 16.0); let cell = vec2f(pick % 4.0, floor(pick / 4.0));
    let level = clamp(log2(26.0 / r) + 0.6 * half, 0.0, 5.0);
    let fuzz = clamp(max(level, 3.6 * soft), 0.0, 4.0);
    var sum = 0.0;
    for (var i = 0; i < 6; i++) {
      let o = (f32(i) / 5.0 * 2.0 - 1.0) * half;
      let spin = shape.w * 97.0 + 0.25 * f32(i);
      let c = cos(spin); let s = sin(spin);
      let q = vec2f(shape.x, shape.y - o) * 0.72;
      let uv = vec2f(c * q.x - s * q.y, (s * q.x + c * q.y) * (1.1 + 0.3 * sin(spin * 1.7))) * 0.5 + 0.5;
      let inside = step(max(abs(uv.x - 0.5), abs(uv.y - 0.5)), 0.49);
      sum += textureSampleLevel(art, artS, (cell + clamp(uv, vec2f(0.03), vec2f(0.97))) * 0.25, fuzz).x * inside;
    }
    a = mix(smear, min(1.0, sum / 6.0 * 1.5) * smoothstep(0.0, 0.25, edge), detail);
  }
  a = clamp(a * lit.y * snow.w, 0.0, 1.0);
  let bright = snow.x * lit.x / (1.0 + 0.3 * lit.x);
  return vec4f(lamp * power * bright * a, a * snow.y);
}`)({ lit, shape, soft, lamp: v.lamp, power: v.power, clear: v.clear, snow: v.snow, art, artS: sampler(art) }) as never;
    m.transparent = true;
    m.depthTest = false;
    m.depthWrite = false;
    m.blending = CustomBlending;
    m.blendEquation = AddEquation;
    m.blendSrc = OneFactor;
    m.blendDst = OneMinusSrcAlphaFactor;
    m.side = DoubleSide;
    const mesh = new Mesh(g, m);
    mesh.frustumCulled = false;
    this.scene.add(mesh);
    this.owned = [g, m];
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
