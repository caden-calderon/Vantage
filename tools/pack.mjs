// Packs the sculpted stone for the page: from baked/lions and baked/stone into public/carved. Rerun after tools/mid.py.
// usage: node tools/pack.mjs [NAME ...]      all of them without names; needs ffmpeg with libaom
// NAME.avif is the baked light. NAME.stone holds its shapes near, mid, far and speck (made here, for stone a few pixels tall,
// lions only; a thinner railing would let the lamps behind it shine through), with whole numbers for floats, each stored as its step from the last, zipped. src/core/stone.ts reads it.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { MeshoptSimplifier } from '../node_modules/three/examples/jsm/libs/meshopt_simplifier.module.js';

const root = join(dirname(new URL(import.meta.url).pathname), '..'), out = join(root, 'public/carved');
/** Triangles in a lion's smallest version. */
const SPECK = 200;
const only = process.argv.slice(2);
mkdirSync(out, { recursive: true });
await MeshoptSimplifier.ready;

/** The meshes of a .glb by the end of their names, moved to where their node puts them. */
function read(path) {
  const b = readFileSync(path), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n)), at = 20 + n + 8, found = {};
  const get = (i) => {
    const a = j.accessors[i], v = j.bufferViews[a.bufferView], T = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array }[a.componentType], size = { SCALAR: 1, VEC2: 2, VEC3: 3 }[a.type];
    const from = b.byteOffset + at + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), n = a.count * size;
    return { data: new T(b.buffer.slice(from, from + n * T.BYTES_PER_ELEMENT)), size };
  };
  for (const node of j.nodes) {
    const p = j.meshes[node.mesh].primitives[0], t = node.translation ?? [0, 0, 0], mesh = { index: Uint32Array.from(get(p.indices).data) };
    if (node.rotation || node.scale) throw new Error(`${path}: ${node.name} is turned or scaled`);
    for (const [k, name] of [['POSITION', 'position'], ['NORMAL', 'normal'], ['TEXCOORD_0', 'uv'], ['_LIGHT', '_light']]) if (k in p.attributes) mesh[name] = get(p.attributes[k]);
    for (let i = 0; i < mesh.position.data.length; i++) mesh.position.data[i] += t[i % 3];
    found[node.name.split('_').pop()] = mesh;
  }
  return found;
}

/** Hands out the other hills' lights from tools/lights.py, six bytes a corner: the skies and the fire here, the other fires and the ice. */
function more(path, meshes) {
  const b = readFileSync(path);
  let at = 0;
  for (const mesh of meshes) {
    const n = mesh.position.data.length / 3, sky = new Float32Array(n * 4), low = new Float32Array(n * 2);
    for (let i = 0; i < n; i++, at += 6) { for (let c = 0; c < 4; c++) sky[i * 4 + c] = b[at + c] / 255; for (let c = 0; c < 2; c++) low[i * 2 + c] = b[at + 4 + c] / 255; }
    Object.assign(mesh, { _sky: { data: sky, size: 4 }, _low: { data: low, size: 2 } });
  }
  if (at !== b.length) throw new Error(`${path} belongs to other shapes: run tools/lights.py again`);
}

/** Triangles reordered so that neighbours share corners the GPU still remembers (Tom Forsyth's method), then corners in order of first use. */
function tidy(mesh) {
  const { index } = mesh, count = mesh.position.data.length / 3, tris = index.length / 3, SIZE = 32;
  const uses = Array.from({ length: count }, () => []);
  for (let t = 0; t < tris; t++) for (let k = 0; k < 3; k++) uses[index[t * 3 + k]].push(t);
  const place = new Int32Array(count).fill(-1), done = new Uint8Array(tris);
  const worth = (v) => uses[v].length === 0 ? -1 : (place[v] < 0 ? 0 : place[v] < 3 ? 0.75 : (1 - (place[v] - 3) / (SIZE - 3)) ** 1.5) + 2 / Math.sqrt(uses[v].length);
  const score = Float64Array.from({ length: count }, (_, v) => worth(v)), sum = (t) => score[index[t * 3]] + score[index[t * 3 + 1]] + score[index[t * 3 + 2]];
  const order = new Uint32Array(index.length);
  let cache = [], next = -1, scan = 0;
  for (let n = 0; n < tris; n++) {
    if (next < 0) { while (done[scan]) scan++; next = scan; }
    const t = next, corners = [index[t * 3], index[t * 3 + 1], index[t * 3 + 2]];
    order.set(corners, n * 3);
    done[t] = 1;
    for (const v of corners) uses[v].splice(uses[v].indexOf(t), 1);
    const was = cache;
    cache = [...corners, ...was.filter((v) => !corners.includes(v))];
    for (const v of cache.splice(SIZE)) { place[v] = -1; score[v] = worth(v); }
    cache.forEach((v, i) => { place[v] = i; score[v] = worth(v); });
    next = -1;
    let best = -1;
    for (const v of cache) for (const u of uses[v]) { const s = sum(u); if (s > best) { best = s; next = u; } }
  }
  const to = new Int32Array(count).fill(-1), from = [];
  for (let i = 0; i < order.length; i++) { const v = order[i]; if (to[v] < 0) { to[v] = from.length; from.push(v); } order[i] = to[v]; }
  const tidied = { index: order };
  for (const k of ['position', 'normal', 'uv', '_light', '_sky', '_low']) if (mesh[k]) {
    const { data, size } = mesh[k], moved = new Float32Array(from.length * size);
    from.forEach((v, i) => moved.set(data.subarray(v * size, v * size + size), i * size));
    tidied[k] = { data: moved, size };
  }
  return tidied;
}

/** How many corners the GPU works out for each triangle, if it remembers the last 24. */
function misses(index) {
  let miss = 0; const q = [];
  for (const v of index) if (!q.includes(v)) { miss++; q.push(v); if (q.length > 24) q.shift(); }
  return miss / (index.length / 3);
}

function speck(far, triangles) {
  const n = far.position.data.length / 3, extra = new Float32Array(n * 6);
  for (let i = 0; i < n; i++) { extra.set(far.normal.data.subarray(i * 3, i * 3 + 3), i * 6); extra.set(far._light.data.subarray(i * 3, i * 3 + 3), i * 6 + 3); }
  const [index, error] = MeshoptSimplifier.simplifyWithAttributes(far.index, far.position.data, 3, extra, 6, [0.2, 0.2, 0.2, 1, 1, 0.5], null, triangles * 3, 1, []);
  return { mesh: { ...far, index }, error };
}

/** Whole numbers from 0 to `top` over the range each part of the vector covers. */
function pack(mesh) {
  const parts = [], head = { triangles: mesh.index.length / 3, corners: mesh.position.data.length / 3, parts: [] };
  // Corners are numbered in order of first use, so each index is the newest number yet, or some steps back from it.
  let newest = 0;
  parts.push(planes(Uint16Array.from(mesh.index, (v) => { const back = newest - v; if (v === newest) newest++; return back; })));
  for (const [name, top] of [['position', 65535], ['normal', 255], ['uv', 65535], ['_light', 255], ['_sky', 255], ['_low', 255]]) {
    if (!mesh[name]) continue;
    const { data, size } = mesh[name], low = [], high = [];
    for (let c = 0; c < size; c++) {
      let a = Infinity, b = -Infinity;
      for (let i = c; i < data.length; i += size) { a = Math.min(a, data[i]); b = Math.max(b, data[i]); }
      // Directions and light keep a fixed scale, so the GPU can read their bytes as they are.
      if (name === 'normal') { a = -1; b = 1; } else if (name !== 'position') { if (a < -0.001 || b > 1.001) throw new Error(`${name} out of range: ${a} to ${b}`); a = 0; b = 1; }
      low.push(a); high.push(b);
      let last = 0;
      const steps = new (top > 255 ? Uint16Array : Uint8Array)(data.length / size);
      for (let i = 0; i < steps.length; i++) { const v = Math.max(0, Math.min(top, Math.round(((data[i * size + c] - a) / (b - a || 1)) * top))); steps[i] = v - last; last = v; }
      parts.push(top > 255 ? planes(steps) : Buffer.from(steps.buffer));
    }
    head.parts.push({ name, size, top, low, high });
  }
  return { head, body: Buffer.concat(parts) };
}

/** All the low bytes, then all the high ones: they zip better apart. */
function planes(words) {
  const b = Buffer.alloc(words.length * 2);
  words.forEach((w, i) => { b[i] = w & 255; b[words.length + i] = w >> 8; });
  return b;
}

let before = 0, after = 0;
for (const kind of ['lions', 'stone']) for (const file of readdirSync(join(root, 'baked', kind)).filter((f) => f.endsWith('_mid.glb'))) {
  const name = basename(file, '_mid.glb'), from = join(root, 'baked', kind, name);
  if (only.length && !only.includes(name)) continue;
  if (!existsSync(`${from}.png`)) throw new Error(`${name} has no light`);
  const { near, mid } = read(`${from}_mid.glb`), { far } = read(`${from}.glb`), lit = existsSync(`${from}_more.bin`);
  if (lit) more(`${from}_more.bin`, [near, mid, far]);
  // Close railings have a picture of them instead.
  if (kind === 'stone') { delete near._sky; delete near._low; }
  const tiny = kind === 'lions' ? speck(far, SPECK) : null;
  const levels = { near, mid, far, ...(tiny && { speck: tiny.mesh }) }, head = {}, bodies = [], told = [];
  for (const [level, mesh] of Object.entries(levels)) {
    const was = misses(mesh.index), t = tidy(mesh), p = pack(t);
    head[level] = p.head; bodies.push(p.body);
    told.push(`${level} ${p.head.triangles} (${was.toFixed(2)} to ${misses(t.index).toFixed(2)} corners each)`);
  }
  const words = Buffer.from(JSON.stringify(head)), size = Buffer.alloc(4);
  size.writeUInt32LE(words.length);
  writeFileSync(join(out, `${name}.stone`), gzipSync(Buffer.concat([size, words, ...bodies]), { level: 9 }));
  // A picture already packed stays as it is, to the byte.
  for (const [file, crf] of [[name, 12], [`${name}_more`, 14]]) {
    const png = join(dirname(from), `${file}.png`), avif = join(out, `${file}.avif`);
    if (!existsSync(png) || (existsSync(avif) && statSync(avif).mtimeMs >= statSync(png).mtimeMs)) continue;
    execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', png, '-vf', 'format=gbrp', '-c:v', 'libaom-av1', '-crf', `${crf}`, '-cpu-used', '3', '-row-mt', '1', '-still-picture', '1', avif]);
  }
  const bytes = (...f) => f.reduce((sum, x) => sum + statSync(x).size, 0), b = bytes(`${from}.png`, `${from}.glb`, `${from}_mid.glb`), a = bytes(join(out, `${name}.stone`), join(out, `${name}.avif`));
  before += b; after += a;
  console.log(`${name}: ${(b / 1e6).toFixed(2)} to ${(a / 1e6).toFixed(2)} MB; ${told.join(', ')}${tiny ? `; speck off by ${(tiny.error * 100).toFixed(1)}%` : ''}`);
}
console.log(`${(before / 1e6).toFixed(1)} to ${(after / 1e6).toFixed(1)} MB`);
