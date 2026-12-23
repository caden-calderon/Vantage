import { BufferAttribute, BufferGeometry } from 'three/webgpu';

interface Part { name: string; size: number; top: number; low: number[]; high: number[] }
interface Shape { triangles: number; corners: number; parts: Part[] }

/** The shapes in a .stone file, by level of detail. tools/pack.mjs writes them and says how. */
export async function loadStone(url: string): Promise<Record<string, BufferGeometry>> {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${url}: ${r.status}`);
  const b = new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const words = new DataView(b.buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + words))) as Record<string, Shape>;
  let at = 4 + words;
  /** Low bytes, then high ones if there are any. */
  const take = (n: number, wide: boolean) => {
    const out = new Uint16Array(n);
    for (let i = 0; i < n; i++) out[i] = b[at + i] | (wide ? b[at + n + i] << 8 : 0);
    at += wide ? n * 2 : n;
    return out;
  };
  const shapes: Record<string, BufferGeometry> = {};
  for (const [level, shape] of Object.entries(head)) {
    const g = (shapes[level] = new BufferGeometry()), index = take(shape.triangles * 3, true);
    // Steps back from the newest corner yet.
    for (let i = 0, newest = 0; i < index.length; i++) { const back = index[i]; index[i] = newest - back; if (!back) newest++; }
    g.setIndex(new BufferAttribute(index, 1));
    for (const { name, size, top, low, high } of shape.parts) {
      // The other lights are many and need little: they stay the bytes they came as, four to a corner.
      if (name === '_sky' || name === '_low') {
        const out = new Uint8Array(shape.corners * 4);
        for (let c = 0; c < size; c++) { const steps = take(shape.corners, false); for (let i = 0, v = 0; i < steps.length; i++) out[i * 4 + c] = v = (v + steps[i]) & 255; }
        g.setAttribute(name, new BufferAttribute(out, 4, true));
        continue;
      }
      const out = new Float32Array(shape.corners * size);
      for (let c = 0; c < size; c++) {
        const steps = take(shape.corners, top > 255), k = (high[c] - low[c]) / top;
        for (let i = 0, v = 0; i < steps.length; i++) { v = (v + steps[i]) & top; out[i * size + c] = low[c] + v * k; }
      }
      g.setAttribute(name, new BufferAttribute(out, size));
    }
  }
  return shapes;
}
