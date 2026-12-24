import { Vector2, Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';

/** What every part of the scene is drawn from: where the eye is, the time, and the look. Light is counted in table lamps of 60 W. */
export function createView() {
  return {
    eye: uniform(new Vector3()), right: uniform(new Vector3()), up: uniform(new Vector3()), ahead: uniform(new Vector3()),
    /** Tangents of half the field of view, across and up. */
    lens: uniform(new Vector2()),
    /** How many times larger things are drawn than eyes would have them on the page this was first tuned on: 945 lines, 62 degrees. What is worth drawing at some distance is worth it at so many times that distance. */
    tele: uniform(1),
    /** Half the drawing size in pixels. */
    pixels: uniform(new Vector2()),
    /** The same of the page, which the tape is played on. */
    page: uniform(new Vector2()),
    /** The snow's clock, and everyone else's. */
    time: uniform(0), clock: uniform(0), frame: uniform(0),
    /** How far the wind has blown so far, and how fast the walker is moving. */
    drift: uniform(new Vector3()), walk: uniform(new Vector3()),
    /** Extinction per metre, forwardness, how much of the night sky the snow in the air passes on. */
    air: uniform(new Vector3(0.0105, 0.7, 1.0)),
    /** Mean wind, and what it is blowing right now with its gusts, metres a second. */
    wind: uniform(new Vector3(-0.42, -1.05, 0.3)), gale: uniform(new Vector3()),
    /** Seconds in which a falling flake leaves its streak: of an eye, or of the camcorder's shutter. */
    open: uniform(0.0075),
    /** How much snow falls. */
    snowfall: uniform(1),
    /** Flakes: brightness, how far they hide what is behind, brightness of the far sheets, density of each flake. */
    snow: uniform(new Vector4(2.6, 0.7, 1.5, 1.0)),
    /** Night sky: what an open white surface gets from it, all told. */
    night: uniform(new Vector3(0.00014, 0.00054, 0.00158)),
    /** Colour of the sodium lamps, which changes as they warm. */
    sodium: uniform(new Vector3(1, 0.26, 0.0)),
    exposure: uniform(225),
  };
}
export type View = ReturnType<typeof createView>;
