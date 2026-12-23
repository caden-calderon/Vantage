import type { Vector3 } from 'three/webgpu';
import { RAIL_X, SWELL, RISE } from './layout';

const EYE = 1.62, FAR = 60;

/** Metres to the snow, the railing or the far haze: what eyes looking this way settle on. */
export function sight(p: Vector3, yaw: number, pitch: number): number {
  const flat = Math.cos(pitch), x = -Math.sin(yaw) * flat, z = -Math.cos(yaw) * flat, w = (2 * Math.PI) / SWELL;
  const fall = -Math.sin(pitch) - RISE * 0.5 * w * Math.sin(w * p.z) * z;
  let d = fall > 0.02 ? EYE / fall : FAR;
  if (Math.abs(x) > 0.02) {
    const rail = (RAIL_X - Math.sign(x) * p.x) / Math.abs(x), at = EYE - fall * rail;
    if (at > 0 && at < 1.5) d = Math.min(d, rail);
  }
  return Math.min(FAR, d);
}
