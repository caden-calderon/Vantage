type Numbers = Uint8Array | Uint16Array | Uint32Array | Int8Array | Int16Array | Float32Array;
const TYPES = { u8: Uint8Array, u16: Uint16Array, u32: Uint32Array, i8: Int8Array, i16: Int16Array, f32: Float32Array, f16: Uint16Array };

export interface Crate { head: Record<string, never>; get<T extends Numbers = Float32Array>(name: string): T; has(name: string): boolean; shape(name: string): number[] }

/** Named arrays in one gzipped file. tools/pack.py writes them and says how. Half floats come as the bits they are. */
export async function openCrate(url: string): Promise<Crate> {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`${url}: ${r.status}`);
  const b = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const long = new DataView(b).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, long))) as Record<string, [keyof typeof TYPES, number[], number]>;
  return {
    head: (head[''] ?? {}) as never,
    has: (name) => name in head,
    shape: (name) => head[name][1],
    get: (name) => {
      const at = head[name];
      if (!at) throw new Error(`${url}: no ${name}`);
      return new TYPES[at[0]](b, 4 + long + at[2], at[1].reduce((x, y) => x * y, 1)) as never;
    },
  };
}
