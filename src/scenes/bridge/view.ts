import { Color, Vector2, Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';

/** What every part of the scene is drawn from: where the eye is, the time, and the look. */
export function createView() {
  return {
    eye: uniform(new Vector3()), right: uniform(new Vector3()), up: uniform(new Vector3()), ahead: uniform(new Vector3()),
    /** Tangents of half the field of view, across and up. */
    lens: uniform(new Vector2()),
    /** Half the drawing size in pixels. */
    pixels: uniform(new Vector2()),
    time: uniform(0), frame: uniform(0),
    /** How far the wind has blown so far, and how fast the walker is moving. */
    drift: uniform(new Vector3()), walk: uniform(new Vector3()),
    /** Extinction per metre, forwardness, multiple scattering. */
    air: uniform(new Vector3(0.024, 0.7, 0.14)),
    lamp: uniform(new Color(1.0, 0.465, 0.064)),
    power: uniform(1.0), ambient: uniform(0.026), exposure: uniform(5.6),
    /** Mean wind, and what it is blowing right now with its gusts, metres a second. */
    wind: uniform(new Vector3(-1.05, -1.2, 0.85)), gale: uniform(new Vector3()),
    /** Flakes: brightness, how far they hide what is behind, brightness of the far sheets, density of each flake. */
    snow: uniform(new Vector4(4.2, 0.75, 1.7, 1.0)),
  };
}
export type View = ReturnType<typeof createView>;
