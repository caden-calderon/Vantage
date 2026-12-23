import { BufferGeometry, Float32BufferAttribute, Mesh, NodeMaterial, PerspectiveCamera, RenderPipeline, type Vector3, type WebGPURenderer } from 'three/webgpu';
import { pass, positionGeometry, rtt, sampler, screenCoordinate, screenUV, texture, texture3D, vec4 } from 'three/tsl';
import type { Lean } from '../../audio/lean';
import type { Look } from '../../core/gaze';
import { Glow, deviceOf } from '../../core/glow';
import type { Ground, Step } from '../../core/walker';
import { Bolt } from './bolt';
import { Fires } from './fires';
import { Footprints } from './footprints';
import { cloud, clumps, veilTile } from './flurry';
import { compose, march } from './haze';
import { HALF_WIDTH, WRAP, deckHeight } from './layout';
import { develop } from './lens';
import { Optics, type Visitor } from './optics';
import { sight } from './sight';
import { Snowfall } from './snow';
import type { Carvings } from './carvings';
import { Solids } from './solids';
import { MOODS } from './moods';
import { Strange } from './strange';
import { createView } from './view';

export interface Quality { flakes: number; fogScale: number; fogSteps: number; samples: number }

/** Named views: x, z, yaw, pitch. The first is the reference video's frame. */
export const SHOTS: Record<string, [number, number, number, number]> = {
  hero: [-0.35, 47, 0, 0.13], crest: [0.4, 6, 0.03, 0.1], rail: [2.0, 40, -0.62, -0.12], lion: [2.45, 39.6, -1.0, -0.06],
  deck: [0, 30, 0.1, -0.75], over: [2.75, 20, -1.45, -0.35], up: [0, 30, 0, 0.75], back: [0.3, -20, Math.PI, 0.1],
};

export class BridgeScene {
  readonly camera = new PerspectiveCamera(62, 1, 0.08, 400);
  readonly view = createView();
  readonly optics = new Optics();
  readonly strange: Strange;
  readonly ground: Ground = {
    height: (_x, z) => deckHeight(z),
    confine: (p: Vector3) => { const room = this.fires.room(p.x, p.z, HALF_WIDTH - 0.35); p.x = Math.max(-room, Math.min(room, p.x)); },
    wrap: (p: Vector3) => { if (Math.abs(p.z) > WRAP / 2) { const by = -Math.sign(p.z) * WRAP; p.z += by; this.view.moods.moved(by); this.view.storm.shift(by); this.bolt.shift(by); this.strange.shift(by); this.solids.shift(by); this.moved = true; } },
    sight,
  };
  /** The world was moved under the walker: shade drawn before lies elsewhere now. */
  private moved = false;
  private blown = { now: -1, time: -1, gust: 0 };
  private prints = new Footprints();
  private cloud = cloud();
  private fires = new Fires();
  private solids: Solids;
  private snow!: Snowfall;
  private bolt!: Bolt;
  private pipeline: RenderPipeline;
  private disposables: { dispose(): void }[] = [];

  constructor(private renderer: WebGPURenderer, quality: Quality, carvings: Carvings) {
    performance.mark('solids');
    this.strange = new Strange(carvings);
    this.solids = new Solids(this.view, this.prints.texture, carvings, this.cloud, this.strange.wake, this.strange.above, this.fires);
    this.solids.scene.add(this.strange.colossus);
    this.strange.onStep = (s) => { this.step(s); this.onFollowed(s); };
    performance.mark('pipeline');
    this.pipeline = this.buildPipeline(quality);
    performance.mark('built');
  }

  private buildPipeline(q: Quality): RenderPipeline {
    const v = this.view, { air, moods, power, exposure } = v, { wake } = this.strange;
    const solids = pass(this.solids.scene, this.camera, { samples: q.samples, storeMultisampledColorBuffer: false, storeMultisampledDepthBuffer: false });
    const solidTex = solids.getTextureNode();

    const clumpArt = clumps(), tileArt = veilTile(v.wind.value.x / v.wind.value.y, v.wind.value.z / v.wind.value.y), cloudArt = this.cloud;
    const cloudTex = texture3D(cloudArt), tile = texture(tileArt);
    const sky = { cloud: cloudTex, cloudS: sampler(cloudTex as never) };
    const fog = rtt(march(q.fogSteps)({ uv: screenUV, pixel: screenCoordinate.xy, clear: solidTex.a, eye: v.eye, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens, air, drift: v.drift, frame: v.frame, ...moods.place, wake, above: this.strange.above, ...moods.paints, ...sky }), null, null, { depthBuffer: false });
    fog.setResolutionScale(q.fogScale);

    const clear = texture(solids.renderTarget.texture, screenUV).a;
    this.snow = new Snowfall(q.flakes, { ...v, wake, ...this.fires.lit, burning: this.fires.burning, flow: this.strange.flow, clear }, clumpArt, cloudTex);
    this.fires.paint({ ...v, clear }, cloudTex);
    // The air covers the whole picture, then the flakes go over it, all in one pass.
    const behind = new NodeMaterial();
    behind.vertexNode = vec4(positionGeometry.xy, 0, 1);
    behind.fragmentNode = compose({ uv: screenUV, solid: solidTex.sample(screenUV).min(6), // now and then one far pixel comes out absurdly bright, and the glow makes a flare of it
      fog, ...moods.place, wake, ...moods.paints, power,
      eye: v.eye, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens, pixels: v.pixels, air, drift: v.drift, snow: v.snow, flash: v.storm.flash, ...v.storm.glows, tile, tileS: sampler(tile), ...sky });
    behind.depthTest = behind.depthWrite = false;
    const sheet = new BufferGeometry().setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)), backdrop = new Mesh(sheet, behind);
    backdrop.frustumCulled = false;
    this.fires.flames.renderOrder = -1;
    this.snow.scene.add(backdrop, this.fires.flames);
    this.bolt = new Bolt(v, v.storm, fog, solidTex, cloudTex);
    v.storm.onChannel = (seed, foot, distance) => this.bolt.form(seed, foot, distance);
    this.snow.scene.add(this.bolt.group);
    const drawn = pass(this.snow.scene, this.camera, { samples: 0, depthBuffer: false }), hdr = drawn.getTextureNode();
    const glow = new Glow(drawn, deviceOf(this.renderer)), o = this.optics, [b0, b1, b2, b3] = o.breath.clouds;
    o.watch(glow.texture);
    const pipeline = new RenderPipeline(this.renderer, develop({ uv: screenUV, pixel: screenCoordinate.xy, hdr, smp: sampler(hdr), halo: glow.out, solid: solidTex, exposure, frame: v.frame, look: o.look, state: o.state,
      eye: v.eye, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens, moved: o.moved, right0: o.right, up0: o.up, ahead0: o.ahead, feet: o.feet, glowing: moods.air, lit: moods.glow, burn: moods.burn, shade: moods.shade, power, air, t: v.clock, b0, b1, b2, b3, thickness: o.breath.thickness, ...sky }));
    pipeline.outputColorTransform = false;
    this.disposables.push(solids, fog, behind, sheet, drawn, glow, pipeline, clumpArt, tileArt, cloudArt);
    return pipeline;
  }

  resize(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  /** A phone sees a narrower slice than two eyes do. */
  set look(look: Look) {
    this.optics.set(look);
    this.camera.fov = look === 'video' ? 54 : 62;
    this.camera.updateProjectionMatrix();
  }

  /** Somebody else's step fell. */
  onFollowed: (s: Step) => void = () => {};

  step(s: Step): void { this.prints.add(this.renderer, s); }

  /** `now` runs on the scene's own clock, so a given moment always draws the same frame. */
  render(now: number, frame: number, velocity: Vector3, visitor?: Visitor): void {
    const v = this.view, c = this.camera;
    v.frame.value = frame;
    // Whatever lives goes on by `real`; the snow has a clock of its own, which can be held.
    const passed = now - this.blown.now, real = passed > 0 && passed < 0.5 ? passed : 0;
    c.updateMatrixWorld();
    c.matrixWorld.extractBasis(v.right.value, v.up.value, v.ahead.value);
    v.ahead.value.negate();
    v.eye.value.setFromMatrixPosition(c.matrixWorld);
    v.moods.update(real, v.eye.value.z);
    this.fires.update(now % 3600, v.eye.value, this.strange.above.value, (z) => v.moods.firesAt(z) * this.strange.wakes(z));
    // The first hill stays as it was filmed.
    const m = v.moods.mood, n = MOODS.length, off = m - n * Math.round(m / n);
    v.storm.update(real, Math.abs(off) < 0.5, Math.min(1, 2 * Math.max(...v.moods.air.value.toArray())));
    this.strange.update(real, this.camera.position, v.ahead.value, Math.hypot(velocity.x, velocity.z), v.storm.flash.value.b > 0, v.moods.mood);
    v.clock.value = now % 3600;
    const time = now - this.strange.behind, dt = time - this.blown.time, flow = this.strange.flow.value;
    v.time.value = time % 3600;
    // Gusts are part of the distance blown, never a changing speed times the clock; a mood's own wind is added up as it blows.
    const gust = time + 0.9 * Math.sin(time * 0.37) + 0.4 * Math.sin(time * 0.91 + 1);
    const w = v.wind.value;
    const gale = 1 + 0.9 * 0.37 * Math.cos(time * 0.37) + 0.4 * 0.91 * Math.cos(time * 0.91 + 1);
    const { haze, snowfall, wind, fall } = v.moods.now;
    if (dt > 0 && dt < 0.5) {
      const blow = (gust - this.blown.gust) * wind;
      v.drift.value.x += w.x * blow; v.drift.value.y += w.y * dt * fall; v.drift.value.z += w.z * blow;
    } else if (dt) v.drift.value.set(w.x * gust, w.y * time, w.z * gust);
    this.blown = { now, time, gust };
    v.gale.value.set(w.x * gale * wind, w.y * fall, w.z * gale * wind).multiplyScalar(flow);
    v.air.value.x = v.thick.value * haze;
    v.snowfall.value = snowfall;
    v.walk.value.copy(velocity);
    this.optics.update(now, frame === 0, c, v.gale.value, velocity, visitor);
    this.solids.heedful = this.strange.on.lions;
    this.solids.mirror = this.strange.above.value;
    this.solids.follow(v.eye.value, c);
    // Also before the first frame, so that no shader is left to be built when the first flash comes.
    if (this.moved && v.storm.flash.value.b > 0) this.solids.gather(this.renderer, v.eye.value, v.storm.source.value);
    this.moved = false;
    if (v.storm.gathering) { v.storm.gathering = false; this.solids.gather(this.renderer, v.eye.value, v.storm.source.value); this.strange.rise(v.eye.value, v.storm.base); }
    this.prints.follow(this.renderer, v.eye.value.z);
    const t = Math.tan((c.fov * Math.PI) / 360);
    v.lens.value.set(t * c.aspect, t);
    this.bolt.update(c, v.storm);
    this.renderer.getDrawingBufferSize(v.pixels.value).multiplyScalar(0.5);
    this.pipeline.render();
    this.optics.expose(this.renderer);
  }

  /** What there is to hear: the mood's lean, and how hard it blows now against that mood's mean. Snow held still is silent. */
  get heard(): { lean: Lean; gust: number } {
    const { sound, now } = this.view.moods, flow = this.strange.flow.value;
    return { lean: { ...sound, wind: sound.wind * flow, snowfall: sound.snowfall * flow }, gust: flow > 0.01 ? this.view.gale.value.x / (this.view.wind.value.x * now.wind * flow) : 1 };
  }

  dispose(): void {
    for (const d of [...this.disposables, this.strange, this.view.moods, this.optics, this.solids, this.bolt, this.snow, this.fires, this.prints]) d.dispose();
  }
}
