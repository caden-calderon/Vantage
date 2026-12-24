import { GPUTimer, RenderTarget, Vector3, type WebGPURenderer } from 'three/webgpu';
import type { BridgeScene } from '../scenes/bridge';
import type { Look } from './gaze';
import { MOVES } from './moves';
import { Walker } from './walker';

type View = [x: number, z: number, yaw: number, pitch: number];

/** Draws offscreen on request, so frames and timings do not depend on how the browser puts a page on screen. */
export function expose(renderer: WebGPURenderer, scene: BridgeScene, shots: Record<string, View>, adapter: string, look: Look): Record<string, unknown> {
  // ?p.exposure=4 or ?p.air=0.02,0.7,0.1 tries another look without an edit.
  for (const [k, v] of new URLSearchParams(location.search)) {
    if (k === 'mood') scene.view.moods.stage.value = Number(v);
    if (!k.startsWith('p.')) continue;
    const u = (scene.view as unknown as Record<string, { value: unknown }>)[k.slice(2)], n = v.split(',').map(Number);
    if (typeof u.value === 'number') u.value = n[0]; else (u.value as Vector3).fromArray(n);
  }
  const target = new RenderTarget(16, 16, { depthBuffer: false });
  const walker = new Walker(scene.camera, scene.ground, document.createElement('div'));
  walker.onStep = (s) => scene.step(s);
  walker.look = look;
  const still = new Vector3();
  let from = 0, strike: (() => void) | null = null;
  let job: (() => void) | null = null;
  void renderer.setAnimationLoop(() => job?.());
  const frames = (n: number, draw: (i: number) => void) => new Promise<void>((done) => {
    let i = 0;
    job = () => { draw(i++); if (i >= n) { job = null; done(); } };
  });
  const size = (w: number, h: number) => { renderer.setPixelRatio(1); renderer.setSize(w, h, false); target.setSize(w, h); scene.resize(w / h); };
  const draw = (time: number, i: number, v: Vector3) => { renderer.setRenderTarget(target); scene.render(time, i, v, walker); renderer.setRenderTarget(null); };
  const view = (v: string | View) => { const at = typeof v === 'string' ? shots[v] : v; if (!at) throw new Error(`No view called ${String(v)}`); walker.place(...at); };

  /** Read the target back. Rows arrive padded to 256 bytes, except the last. */
  const picture = async (w: number, h: number): Promise<HTMLCanvasElement> => {
    const raw = new Uint8Array((await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h)).buffer);
    const padded = Math.ceil((w * 4) / 256) * 256, row = raw.length >= padded * (h - 1) + w * 4 ? padded : w * 4;
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d')!, image = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) image.data.set(raw.subarray(y * row, y * row + w * 4), y * w * 4);
    for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255;
    ctx.putImageData(image, 0, 0);
    return canvas;
  };

  return {
    ready: true, adapter, inside: () => scene, moves: Object.keys(MOVES),
    /** Lightning at the start of the next clip, from where that stands: metres off, or as it comes. */
    strike: (seed: number, facing?: number, distance?: number) => { strike = () => scene.view.storm.strike(seed, facing, distance); },
    nextMood: () => { scene.view.moods.next(walker.position.z); },
    mood: (n: number) => { scene.view.moods.stage.value = n; },
    /** Exposure now: stops from the base, how fast they change, their goal, brightness metered. */
    exposure: () => scene.optics.read(renderer),
    shoot: async (v: string | View, time: number, w: number, h: number, walkFor = 0): Promise<string> => {
      size(w, h); view(v);
      for (let t = 0; t < walkFor; t += 1 / 30) walker.update(1 / 30, true);
      await frames(3, () => draw(time, 0, walkFor ? walker.velocity : still));
      return (await picture(w, h)).toDataURL('image/png');
    },
    /** One frame of a moving shot at 30 frames a second: a movement from moves.ts, or 'side' step across the deck. The body lives at 60. */
    clip: async (v: string | View, move: string, i: number, w: number, h: number): Promise<string> => {
      const m = MOVES[move];
      if (i === 0) {
        size(w, h); view(v); from = walker.yaw;
        if (m) for (let t = -m.warm; t < 0; t += 1 / 60) walker.update(1 / 60, m.intent(0));
      }
      if (m) for (let k = 0; k < 2; k++) {
        const t = (i + k / 2) / 30;
        walker.yaw = from + (m.turn?.(t) ?? 0);
        walker.update(1 / 60, m.intent(t));
      } else {
        const x = -2.6 * Math.cos((i / 120) * Math.PI);
        walker.velocity.set((x - walker.position.x) * 30, 0, 0);
        const speed = walker.velocity.clone();
        walker.place(x, walker.position.z, walker.yaw, walker.pitch);
        walker.velocity.copy(speed);
      }
      // Exposure needs a frame or two to know where it starts.
      if (i === 0 && strike) { await frames(2, () => draw(20, 0, walker.velocity)); strike(); strike = null; }
      await frames(i === 0 ? 3 : 1, () => draw(20 + i / 30, i, walker.velocity));
      return (await picture(w, h)).toDataURL('image/jpeg', 0.92);
    },
    /** GPU milliseconds a frame while walking ahead from a view, or during another movement. */
    time: async (v: string | View, w: number, h: number, move = 'walk', count = 120): Promise<{ median: number; p95: number }> => {
      size(w, h); view(v);
      const m = MOVES[move], start = walker.yaw;
      const timer = new GPUTimer(renderer), out: Promise<{ delta: number } | null>[] = [];
      await frames(count, (i) => { walker.yaw = start + (m.turn?.(i / 60) ?? 0); walker.update(1 / 60, m.intent(i / 60)); timer.begin(); draw(20 + i / 60, i, walker.velocity); out.push(timer.end()); });
      const ms = (await Promise.all(out)).slice(20).flatMap((r) => (r ? [r.delta] : [])).sort((a, b) => a - b);
      return { median: ms[Math.floor(ms.length / 2)], p95: ms[Math.floor(ms.length * 0.95)] };
    },
  };
}
