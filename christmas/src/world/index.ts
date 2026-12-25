import { BufferGeometry, Float32BufferAttribute, Frustum, Matrix4, Mesh, NodeMaterial, PerspectiveCamera, RenderPipeline, Scene, Vector2, type Vector3, type WebGPURenderer } from 'three/webgpu';
import { pass, positionGeometry, rtt, sampler, screenCoordinate, screenUV, texture, texture3D, vec4 } from 'three/tsl';
import type { Look } from '../core/gaze';
import { Glow, deviceOf } from '../core/glow';
import type { Ground, Step } from '../core/walker';
import { Bulbs } from './bulbs';
import { Company } from './company';
import type { World } from './data';
import { cloud, clumps, veilTile } from './flurry';
import { Floors, type Surface } from './floors';
import { GroundMesh } from './ground';
import { compose, march } from './haze';
import { D, W, way, wrap } from './layout';
import { Camcorder, DRAWN, tallness } from './camcorder';
import { develop } from './lens';
import { createLight } from './light';
import { Mirrors, placesOf } from './mirrors';
import { Moving } from './moving';
import { Obstacles } from './obstacles';
import { Omen } from './omen';
import { Optics, type Visitor } from './optics';
import { Power } from './power';
import { Prints } from './prints';
import { Smoke } from './smoke';
import { Snowfall } from './snow';
import { Solids } from './solids';
import { Trees } from './trees';
import { createView } from './view';

export interface Quality { flakes: number; fogScale: number; fogSteps: number; samples: number }

/** Named views: x, z, yaw, pitch. */
export const SHOTS: Record<string, [number, number, number, number]> = {
  hero: [30, 36, 1.25, 0.03], street: [-52, 24, -2.2, 0.05], show: [48, 22, -1.9, 0.08], window: [64.5, 15.5, -1.9, 0.02], park: [-31, 14, -1.5, 0.12], tree: [-3, 14, -1.1, 0.25], woods: [100, 9, 1.55, 0.02], back: [84, 5, 1.6, 0.05],
  hill: [9, -9, 2.6, -0.05], down: [20, 33, 1.0, -0.7], lamp: [2, 41, 0.5, 0.2], dark: [-18, 40, 2.9, 0.05],
};

/** Extinction per metre on the street. */
const CLEAR = 0.0105;

interface Scaled { setResolutionScale(k: number): unknown }

export class Christmas {
  readonly camera = new PerspectiveCamera(62, 1, 0.06, 260);
  readonly view = createView();
  readonly optics = new Optics();
  readonly power: Power;
  readonly omen: Omen;
  readonly ground: Ground;
  readonly scene = new Scene();
  private land: GroundMesh;
  private prints: Prints;
  private mirrors: Mirrors;
  private solids: Solids;
  private trees: Trees;
  private bulbs: Bulbs;
  private moving: Moving;
  private snow!: Snowfall;
  private blocks: Obstacles;
  private floors: Floors;
  /** 0 outside, 1 well inside a house: what ears go by. */
  inside = 0;
  private light;
  private pipeline: RenderPipeline;
  tape!: Camcorder;
  private solidPass!: Scaled;
  private drawnPass!: Scaled;
  private fogPass!: Scaled;
  private fogScale = 0.5;
  private sharp = 0;
  private cloud = cloud();
  private blown = { now: -1, gust: 0 };
  private frustum = new Frustum();
  private all = new Matrix4();
  private disposables: { dispose(): void }[] = [];

  private road: [number, number][];
  private samples: number;
  /** Pictures drawn so far. */
  private drawn = 0;

  constructor(private renderer: WebGPURenderer, quality: Quality, world: World) {
    this.road = world.head.road.line;
    this.power = new Power(world);
    this.light = createLight(world, this.power);
    this.prints = new Prints(world.head);
    this.land = new GroundMesh(this.view, world, this.light, this.prints);
    this.mirrors = new Mirrors(deviceOf(renderer), placesOf(world));
    this.solids = new Solids(this.view, world, this.light, this.power, this.optics.state, this.land.snow, this.optics.look, this.mirrors);
    this.trees = new Trees(this.view, world, this.light, this.land.snow);
    this.bulbs = new Bulbs(this.view, world, this.power, this.land.ice, this.optics.state);
    this.moving = new Moving(this.view, world, this.light, this.power);
    this.blocks = new Obstacles(world.head.solids);
    this.floors = new Floors(world.head.floors ?? [], world.head.lots);
    this.omen = new Omen(this.view, world);
    this.omen.onGone = () => { this.moving.visited(); this.onGone(); };
    this.scene.add(this.omen.group, this.solids.scene, this.trees.scene, ...this.land.meshes, this.bulbs.sparks, this.bulbs.glass, this.bulbs.mirrored, this.moving.group);
    this.ground = {
      height: (x, z, y) => this.floors.at(x, z, y)?.y ?? this.land.height(x, z) + 0.02 * this.land.under(x, z).packed,
      confine: (p) => this.blocks.confine(p, this.floors.indoors(p.x, p.z) ? 1 : this.inside),
      wrap: (p) => { const [x, z] = wrap(p); if (x || z) { this.optics.shift(x, z); this.omen.shift(x, z); } },
      sight: (p, yaw, pitch) => this.blocks.sight(p, yaw, pitch),
    };
    this.samples = quality.samples;
    this.pipeline = this.buildPipeline(quality, world);
  }

  private buildPipeline(q: Quality, world: World): RenderPipeline {
    const v = this.view, { place } = this.light;
    const solids = pass(this.scene, this.camera, { samples: q.samples, storeMultisampledColorBuffer: false, storeMultisampledDepthBuffer: false }), solidTex = solids.getTextureNode();
    const clumpArt = clumps(), tileArt = veilTile(v.wind.value.x / v.wind.value.y, v.wind.value.z / v.wind.value.y), cloudTex = texture3D(this.cloud), tile = texture(tileArt), sky = { cloud: cloudTex, cloudS: sampler(cloudTex as never) };
    const see = { eye: v.eye, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens };
    const fog = rtt(march(q.fogSteps)({ uv: screenUV, pixel: screenCoordinate.xy, clear: solidTex.a, ...see, air: v.air, night: v.night, drift: v.drift, frame: v.frame, ...place, ...sky }), null, null, { depthBuffer: false });
    fog.setResolutionScale(q.fogScale);
    this.solidPass = solids; this.fogPass = fog; this.fogScale = q.fogScale;
    const clear = texture(solids.renderTarget.texture, screenUV).a;
    this.snow = new Snowfall(q.flakes, { ...v, clear }, this.light, clumpArt, cloudTex);
    // The air covers the whole picture, then the flakes go over it, all in one pass.
    const behind = new NodeMaterial();
    behind.vertexNode = vec4(positionGeometry.xy, 0, 1);
    behind.fragmentNode = compose({ uv: screenUV, solid: solidTex.sample(screenUV), fog, ...see, pixels: v.pixels, air: v.air, night: v.night, drift: v.drift, snow: v.snow, ...place, tile, tileS: sampler(tile), omenLead: this.omen.lead, omenLamp: this.omen.lantern, t: v.clock, ...sky });
    behind.depthTest = behind.depthWrite = false;
    const sheet = new BufferGeometry().setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)), backdrop = new Mesh(sheet, behind);
    backdrop.frustumCulled = false; backdrop.renderOrder = -2;
    const smoke = new Smoke({ ...v, clear }, world, this.light, cloudTex);
    this.snow.scene.add(backdrop, smoke.mesh, this.bulbs.halos(v, this.power, clear));
    this.disposables.push(smoke);
    const drawn = pass(this.snow.scene, this.camera, { samples: 0, depthBuffer: false }), hdr = drawn.getTextureNode(), glow = new Glow((this.drawnPass = drawn), deviceOf(this.renderer)), o = this.optics, [b0, b1, b2, b3] = o.breath.clouds;
    o.watch(glow.texture, solids.renderTarget.texture, v.lens);
    const flat = texture(drawn.renderTarget.texture), air = { night: v.night, t: v.clock, b0, b1, b2, b3, thickness: o.breath.thickness, ...place, ...sky };
    const tape = this.tape = new Camcorder(o, glow, { hdr: flat, smp: sampler(flat), halo: texture(glow.texture), haze: texture(fog.value), exposure: v.exposure, passes: this.omen.past, ...see, ...air });
    const pipeline = new RenderPipeline(this.renderer, develop({ uv: screenUV, pixel: screenCoordinate.xy, hdr, smp: sampler(hdr), halo: glow.out, solid: solidTex, exposure: v.exposure, frame: v.frame, look: o.look, wide: o.wide, page: v.page, state: o.state, ...see, feet: o.feet, ...air, ...tape.tape }));
    pipeline.outputColorTransform = false;
    this.disposables.push(solids, fog, behind, sheet, drawn, glow, tape, pipeline, clumpArt, tileArt, this.cloud);
    return pipeline;
  }

  /** How many times finer than needed the scene is drawn for the tape: for films, which have the time. */
  fine = 1;
  /** By how much of the page, across and down, the camera's grid was moved for a photograph: what is worked out along rays has to go with it. */
  readonly nudge = new Vector2();

  resize(aspect: number): void {
    const video = this.optics.look.value > 0.5, { camera, view, optics } = this;
    camera.aspect = aspect; camera.fov = video ? tallness(aspect, optics.zoom.times) : 62; camera.updateProjectionMatrix();
    // For the tape a good third of the pixels is enough; what that saves goes into what there is to see.
    const tall = this.renderer.getDrawingBufferSize(view.page.value).y || 945, k = video ? Math.min(1, (DRAWN * this.fine) / tall) : 1;
    if (k !== this.sharp) { this.sharp = k; this.solidPass.setResolutionScale(k); this.drawnPass.setResolutionScale(k); this.fogPass.setResolutionScale(k * this.fogScale); }
    view.pixels.value.copy(view.page.value).multiplyScalar(0.5 * k); view.page.value.multiplyScalar(0.5);
    view.tele.value = (Math.tan((31 * Math.PI) / 180) / Math.tan((camera.fov * Math.PI) / 360)) * ((tall * k) / 945);
  }
  /** The camcorder's picture over the whole page, or 4:3 between dark bars. */
  set wide(full: boolean) { this.optics.full = full; }
  set look(look: Look) { this.optics.set(look); this.view.open.value = look === 'video' ? 1 / 60 : 0.0075; this.resize(this.camera.aspect); }

  /** What a foot at that spot stands on. */
  surface(x: number, z: number): Surface { return this.floors.at(x, z, this.level)?.kind ?? 'snow'; }
  /** He is out of sight again. */
  onGone: () => void = () => {};
  /** As if he had been already. */
  visited(): void { this.moving.visited(); this.tape.burnt.midnight(true); }
  /** The date on the tape is about to turn; `struck` is called in that second. */
  midnight(struck: () => void): void { this.tape.burnt.onStrike = struck; this.tape.burnt.midnight(); }
  /** Whether that is in a house, this very moment. */
  indoors(p: Vector3): boolean { return this.floors.indoors(p.x, p.z); }
  /** How high whoever walks here stands. */
  private level: number | undefined;

  step(s: Step): void {
    // Doorsteps and floors take no prints.
    if (this.floors.at(s.x, s.z, this.level)) return;
    this.sink(s);
    this.company.step(s, this.heart);
  }
  private sink(s: { x: number; z: number; heading: number; left: boolean; size?: number }): void {
    const { packed, ice, deep } = this.land.under(s.x, s.z);
    if (ice < 0.6) this.prints.add(s, 0.012 + 0.1 * deep * (1 - packed));
  }
  private company = new Company((f) => this.sink(f));
  under(x: number, z: number) { return this.land.under(x, z); }
  /** 0 on the open street, 1 deep among the trees. */
  cover(p: Vector3): number {
    let near = 1e9;
    for (const [x, z] of this.road) near = Math.min(near, Math.hypot(way(p.x, x, W), way(p.z, z, D)));
    const t = Math.min(1, Math.max(0, (near - 30) / 20)), u = Math.min(1, Math.max(0, (near - 48) / 34));
    this.heart = u * u * (3 - 2 * u);
    return t * t * (3 - 2 * t);
  }
  /** 0 up to the gardens' ends, 1 in the middle of the woods, where it snows so thickly that neither side is seen. */
  private heart = 0;

  /** `now` runs on the scene's own clock, so a given moment always draws the same frame. */
  render(now: number, frame: number, velocity: Vector3, visitor?: Visitor): void {
    const v = this.view, c = this.camera, dt = now - this.blown.now;
    v.frame.value = frame;
    c.updateMatrixWorld();
    c.matrixWorld.extractBasis(v.right.value, v.up.value, v.ahead.value);
    v.ahead.value.negate();
    if (this.nudge.x || this.nudge.y) { const t = 2 * Math.tan((c.fov * Math.PI) / 360); v.ahead.value.addScaledVector(v.right.value, this.nudge.x * t * c.aspect).addScaledVector(v.up.value, -this.nudge.y * t); }
    v.eye.value.setFromMatrixPosition(c.matrixWorld);
    v.clock.value = v.time.value = now % 36000;
    this.power.update(dt > 0 && dt < 0.5 ? dt : 0);
    this.omen.update(dt > 0 && dt < 0.5 ? dt : 0);
    this.level = visitor?.position.y;
    if (visitor && dt > 0 && dt < 0.5) this.inside += ((this.floors.indoors(visitor.position.x, visitor.position.z) ? 1 : 0) - this.inside) * (1 - Math.exp(-dt * 3.5));
    // Gusts are part of the distance blown, never a changing speed times the clock.
    const gust = now + 0.8 * Math.sin(now * 0.23) + 0.35 * Math.sin(now * 0.61 + 1), w = v.wind.value, gale = 1 + 0.8 * 0.23 * Math.cos(now * 0.23) + 0.35 * 0.61 * Math.cos(now * 0.61 + 1);
    if (dt > 0 && dt < 0.5) { const blow = gust - this.blown.gust; v.drift.value.x += w.x * blow; v.drift.value.y += w.y * dt; v.drift.value.z += w.z * blow; } else if (dt) v.drift.value.set(w.x * gust, w.y * now, w.z * gust);
    this.blown = { now, gust };
    v.gale.value.set(w.x * gale, w.y, w.z * gale);
    v.walk.value.copy(velocity);
    this.cover(v.eye.value);
    if (visitor) this.company.update(v.eye.value, v.ahead.value);
    v.air.value.x = CLEAR * (1 + 1.1 * this.heart);
    if (dt > 0 && dt < 0.5 && this.optics.look.value > 0.5) { const z = this.optics.zoom, was = z.at; z.update(dt); if (z.at !== was) this.resize(c.aspect); }
    this.optics.update(now, frame === 0, c, v.gale.value, velocity, visitor, 1 - this.inside);
    this.frustum.setFromProjectionMatrix(this.all.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse), c.coordinateSystem, c.reversedDepth);
    this.land.follow(v.eye.value, this.frustum);
    this.solids.follow(v.eye.value, this.frustum, v.tele.value);
    this.trees.follow(v.eye.value, this.frustum, v.tele.value);
    this.bulbs.follow(v.eye.value);
    this.tape.burnt.update(now);
    this.moving.follow(now, v.eye.value, dt > 0 && dt < 0.5 ? dt : 0);
    this.prints.follow(this.renderer, v.eye.value.x, v.eye.value.z);
    const t = Math.tan((c.fov * Math.PI) / 360);
    v.lens.value.set(t * c.aspect, t);
    this.solids.live.value = this.tape.last;
    // Once everything has been drawn, and its shaders are there, the rooms' reflections are taken.
    if (this.drawn++ === 1) this.reflect();
    this.pipeline.render();
    this.omen.rest();
    this.optics.expose(this.renderer);
  }

  /** Looks round from the middle of every place that has reflections, then puts everything back where the eye is. */
  private reflect(): void {
    const { view: v, camera: c, frustum } = this, seen = { eye: v.eye, right: v.right, up: v.up, ahead: v.ahead, lens: v.lens, pixels: v.pixels }, kept = Object.values(seen).map((u) => u.value.clone()), tele = v.tele.value;
    const stand = (from: PerspectiveCamera, times = 1) => {
      from.matrixWorld.extractBasis(v.right.value, v.up.value, v.ahead.value); v.ahead.value.negate();
      v.eye.value.setFromMatrixPosition(from.matrixWorld);
      frustum.setFromProjectionMatrix(this.all.multiplyMatrices(from.projectionMatrix, from.matrixWorldInverse), from.coordinateSystem, from.reversedDepth);
      this.land.follow(v.eye.value, frustum); this.solids.follow(v.eye.value, frustum, times); this.trees.follow(v.eye.value, frustum, times); this.bulbs.follow(v.eye.value);
    };
    v.lens.value.set(1, 1); v.pixels.value.set(64, 64); v.tele.value = 1;
    this.mirrors.take(this.renderer, this.scene, this.samples, v.night.value, (from) => stand(from));
    v.tele.value = tele;
    stand(c, tele);
    Object.values(seen).forEach((u, i) => (u.value as Vector3).copy(kept[i] as Vector3));
  }

  get gust(): number { return this.view.gale.value.x / this.view.wind.value.x; }

  dispose(): void { for (const d of [...this.disposables, this.power, this.light, this.optics, this.land, this.solids, this.mirrors, this.trees, this.bulbs, this.moving, this.omen, this.snow, this.prints]) d.dispose(); }
}
