import { DoubleSide, FloatType, InstancedMesh, Matrix4, NearestFilter, NodeMaterial, PerspectiveCamera, RedFormat, RenderTarget, RendererUtils, Scene, Vector3, type Vector4, WebGPUCoordinateSystem, type WebGPURenderer } from 'three/webgpu';
import { float, positionWorld, texture, uniform, vec4 } from 'three/tsl';
import { shader } from '../../core/shader';
import { lionOf, postAt, railOf, standLion, standRail } from './bays';
import type { Carvings } from './carvings';
import { BAY, deckHeight } from './layout';

/** Every distance in the map is taken from this, so that nothing there (0) is always farther than stone. */
const FAR = 2000;
/** Bays either way that throw shade. */
const REACH = 14;

/**
 * The railing's and the lions' shade in lightning. Stone does not move, so it is drawn once for each flash, from where the light comes,
 * a moment before it, as the light itself sees it: how near the first stone lies. A close strike is beside the bridge, so its shadows fan out. In between it costs nothing.
 */
export class Shade {
  private scene = new Scene();
  private camera = new PerspectiveCamera();
  private target = new RenderTarget(1024, 3072, { type: FloatType, format: RedFormat, minFilter: NearestFilter, magFilter: NearestFilter });
  private from = uniform(new Vector3(0, 1, 0));
  private matrix = uniform(new Matrix4());
  private casts: { lion: boolean; which: number; side: number; mesh: InstancedMesh }[] = [];
  private material = new NodeMaterial();

  constructor(private carvings: Carvings) {
    this.material.fragmentNode = vec4(float(FAR).sub(positionWorld.distance(this.from)), 0, 0, 1);
    this.material.side = DoubleSide;
    for (const lion of [true, false]) (lion ? carvings.lions : carvings.rails).forEach((c, which) => {
      const shape = c.shapes.far ?? c.shapes.mid ?? c.shapes.near;
      if (shape) for (const side of [1, -1]) {
        const mesh = new InstancedMesh(shape, this.material, 2 * REACH + 1);
        mesh.scale.x = side;
        mesh.frustumCulled = false;
        this.scene.add(mesh);
        this.casts.push({ lion, which, side, mesh });
      }
    });
  }

  get place() { return { map: texture(this.target.texture), matrix: this.matrix, from_: this.from }; }

  draw(renderer: WebGPURenderer, eye: Vector3, source: Vector4, turned: (b: number, side: number) => number): void {
    const { camera } = this, here = Math.floor(eye.z / BAY), m = new Matrix4();
    this.from.value.set(source.x, source.y, source.z);
    for (const c of this.casts) c.mesh.count = 0;
    for (let b = here - REACH; b < here + REACH; b++) for (const side of [1, -1]) {
      const lion = lionOf(b, side) % this.carvings.lions.length, rail = railOf(b, side) % this.carvings.rails.length;
      for (const c of this.casts) if (c.side === side && c.which === (c.lion ? lion : rail)) c.mesh.setMatrixAt(c.mesh.count++, c.lion ? standLion(b, side, m, turned(b, side)) : standRail(b, m));
    }
    for (const c of this.casts) { c.mesh.visible = c.mesh.count > 0; c.mesh.instanceMatrix.needsUpdate = true; }

    // As tight a frame round the deck here as the light sees, its long side along the bridge.
    camera.position.copy(this.from.value);
    camera.up.set(0, 0, 1);
    camera.lookAt(0, deckHeight(eye.z), eye.z);
    camera.updateMatrixWorld();
    const p = new Vector3(), low = new Vector3(1e9, 1e9, 1e9), high = low.clone().negate();
    for (let b = here - REACH; b <= here + REACH; b++) for (const x of [-4.1, 4.1]) for (const y of [-0.1, 2.1]) {
      const z = postAt(b);
      p.set(x, deckHeight(z) + y, z).applyMatrix4(camera.matrixWorldInverse);
      const deep = Math.max(-p.z, 1);
      p.set(p.x / deep, p.y / deep, deep);
      low.min(p); high.max(p);
    }
    const near = Math.max(1, low.z - 1);
    // Set by hand, and already the GPU's kind, or the renderer would work out one of its own.
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.projectionMatrix.makePerspective(low.x * near, high.x * near, high.y * near, low.y * near, near, high.z + 1, WebGPUCoordinateSystem);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    this.matrix.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    const state = RendererUtils.resetRendererState(renderer, {} as never);
    renderer.setClearColor(0x000000, 0);
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(this.scene, camera);
    RendererUtils.restoreRendererState(renderer, state);
  }

  dispose(): void { this.target.dispose(); this.material.dispose(); for (const c of this.casts) c.mesh.dispose(); }
}

/** How much of the flash reaches a place, 0 to 1. The lit cloud is wide, so edges are soft; a channel close by is tall and thin, so edges are keen across it and drawn out along it. */
export const stormShade = shader<'float'>(`
fn stormShade(p: vec3f, n: vec3f, flash: vec3f, source: vec4f, map: texture_2d<f32>, matrix: mat4x4f, from_: vec3f, pixel: vec2f) -> f32 {
  if (flash.b <= 0.0) { return 1.0; }
  let at4 = matrix * vec4f(p + n * 0.12, 1.0); let q = at4.xy / at4.w;
  if (max(abs(q.x), abs(q.y)) > 0.98) { return 1.0; }
  let size = vec2f(textureDimensions(map));
  let at = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5) * size;
  // What throws the shade is a coarser copy of the stone, a few centimetres off here and there.
  let deep = ${FAR + 0.05} - distance(p + n * 0.12, from_);
  // Metres to texels, each way.
  let scale = 0.5 * size / at4.w * vec2f(length(vec3f(matrix[0].x, matrix[1].x, matrix[2].x)), length(vec3f(matrix[0].y, matrix[1].y, matrix[2].y)));
  let spin = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
  // First how far off whatever is in the way stands: the farther, the softer its edge.
  var gap = 0.0; var met = 0.0;
  for (var i = 0; i < 7; i++) {
    let a = f32(i) * 2.39996 + spin; let r = sqrt((f32(i) + 0.5) / 7.0) * 0.3;
    let s = textureLoad(map, vec2i(clamp(at + vec2f(cos(a), sin(a)) * r * scale, vec2f(0.0), size - 1.0)), 0).x;
    if (s > deep) { gap += s - deep; met += 1.0; }
  }
  if (met < 0.5) { return 1.0; }
  let close = smoothstep(400.0, 120.0, source.w);
  let wide = mix(vec2f(clamp(gap / met * 0.065, 0.03, 0.2)), vec2f(clamp(gap / met * 0.1, 0.03, 0.3), clamp(gap / met * 0.012, 0.012, 0.05)), close);
  var lit = 0.0;
  for (var i = 0; i < 16; i++) {
    let a = f32(i) * 2.39996 + spin; let o = vec2f(cos(a), sin(a)) * sqrt((f32(i) + 0.5) / 16.0) * wide;
    let s = textureLoad(map, vec2i(clamp(at + o * scale, vec2f(0.0), size - 1.0)), 0).x;
    // On what faces away, the edge of the stone itself must not stripe it.
    lit += select(1.0, 0.0, s > deep + length(o) * 0.3);
  }
  return lit / 16.0;
}`);
