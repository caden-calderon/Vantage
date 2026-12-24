import { DataTexture, LinearFilter, RedFormat } from 'three/webgpu';

/** Letters as such cameras made them, five dots by seven, each row a number whose bits are the dots. */
const DOTS: Record<string, number[]> = {
  0: [14, 17, 19, 21, 25, 17, 14], 1: [4, 12, 4, 4, 4, 4, 14], 2: [14, 17, 1, 2, 4, 8, 31], 3: [31, 2, 4, 2, 1, 17, 14], 4: [2, 6, 10, 18, 31, 2, 2], 5: [31, 16, 30, 1, 1, 17, 14], 6: [6, 8, 16, 30, 17, 17, 14],
  7: [31, 1, 2, 4, 8, 8, 8], 8: [14, 17, 17, 14, 17, 17, 14], 9: [14, 17, 17, 15, 1, 2, 12], ':': [0, 12, 12, 0, 12, 12, 0], '.': [0, 0, 0, 0, 0, 12, 12], ' ': [0, 0, 0, 0, 0, 0, 0],
  A: [14, 17, 17, 31, 17, 17, 17], C: [14, 17, 16, 16, 16, 17, 14], D: [28, 18, 17, 17, 17, 18, 28], E: [31, 16, 16, 30, 16, 16, 31], M: [17, 27, 21, 21, 17, 17, 17], P: [30, 17, 17, 30, 16, 16, 16],
};
/** Samples and lines of a field that the stamp takes up, and of one dot. */
export const STAMP = { wide: 232, tall: 46, across: 3, down: 2 };

/**
 * Date and hour, burnt into the picture by the camera. Red channel: 1 in the letters, one half in their dark rim.
 * Its clock was set right once and has stood at two minutes to midnight since; nobody in the family has found out how to change it.
 */
export function stamp(): DataTexture {
  const { wide, tall, across, down } = STAMP, on = new Uint8Array(wide * tall), out = new Uint8Array(wide * tall);
  ['PM 11:58', 'DEC. 24 1996'].forEach((line, k) => [...line].forEach((c, i) => DOTS[c].forEach((row, y) => {
    for (let x = 0; x < 5; x++) if ((row >> (4 - x)) & 1) for (let u = 0; u < across; u++) for (let v = 0; v < down; v++) on[(4 + k * 21 + y * down + v) * wide + 8 + (i * 6 + x) * across + u] = 1;
  })));
  for (let y = 0; y < tall; y++) for (let x = 0; x < wide; x++) {
    let near = 0;
    for (let v = -1; v <= 1; v++) for (let u = -2; u <= 2; u++) near = Math.max(near, on[Math.min(tall - 1, Math.max(0, y + v)) * wide + Math.min(wide - 1, Math.max(0, x + u))]);
    out[y * wide + x] = on[y * wide + x] ? 255 : near * 128;
  }
  const t = new DataTexture(out, wide, tall, RedFormat);
  t.minFilter = t.magFilter = LinearFilter; t.needsUpdate = true;
  return t;
}
