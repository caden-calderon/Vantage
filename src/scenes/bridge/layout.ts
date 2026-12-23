/** Metres. The bridge has no ends: it runs along z in long swells, the same 63 bays over and over. y is 0 in the troughs. */
export const SWELL = 150;
export const RISE = 5;
export const BAYS = 63;
export const BAY = SWELL / BAYS;
export const HALF_WIDTH = 3.28;
export const RAIL_X = 3.42;
export const RAIL_TOP = 1.0;
export const LAKE_Y = -2.1;

/** The walker is moved back this far now and then so coordinates stay small. Everything in the world must repeat over it. */
export const WRAP = SWELL * 4;

/** The light strips stand on the cornice, just outside the foot of each railing. */
export const LAMP_X = 3.78;
export const LAMP_Y = 0.02;
/** The upper outer edge of the handrail, which cuts the light off from the deck. */
export const EDGE_X = 3.55;
export const EDGE_Y = 1.0;
/** How far out the ledge reaches that the strips stand on. */
export const LIP_X = 4.1;

export function deckHeight(z: number): number {
  return RISE * (0.5 + 0.5 * Math.cos((2 * Math.PI * z) / SWELL));
}
