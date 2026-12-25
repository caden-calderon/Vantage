// What is filmed: see Take and Still in src/core/film.ts for what each part means.

/** The one long take. Up the lawn, past the ladder nobody came down from, in at the open door, and the television is showing this. */
const home = {
  at: 'ladder:5.5,20', seconds: 52.5, clock: 41, age: 0,
  look: [[0, 0, 'ladder:-0.5,0,2'], [5, 8, 'ladder:-3.9,0.3,2.2'], [11, 13, 'ladder:-4,0.4,3.2'], [15, 17.5, 'ladder:0,-6,1.7'], [24.2, 26, 'ladder:0,-3.1,0.5'], [28, 30, 'ladder:-0.3,-7,1.6'], [32, 37, 'ladder:-4.2,-2.42,0.95']],
  go: [[1.2, ['ladder:3.2,13', 'ladder:0.4,7.2'], 0.8], [15.5, ['ladder:0,4', 'ladder:0,1', 'ladder:0,-1.5'], 0.62], [36, ['ladder:-1.5,-2.2'], 0.4]],
  zoom: [[39.5, 0.52, 0.27]], cut: 48.8,
};

/** Another long one, in the grandmother's house: the empty chair through the lace, in at the door, along the hundred faces, and round to what she had been waiting beside. */
const visit = {
  at: 'grandmother:4.6,12.5', seconds: 57.5, clock: 64, age: 0,
  look: [[0, 0, 'grandmother:2.4,0,1.9'], [4.5, 8.5, 'grandmother:3.7,-1.2,1.35'], [13, 16, 'grandmother:0,0,1.75'], [21, 25, 'grandmother:-0.4,-6,1.65'], [28.5, 31.5, 'grandmother:-0.95,-3.3,1.8'], [35.5, 38.5, 'grandmother:1.2,-0.9,1.6'], [40, 43, 'grandmother:4.3,-1.9,1.35'], [44.5, 48, 'grandmother:3.36,-1.33,0.78']],
  go: [[1, ['grandmother:4.2,5.2'], 0.75], [14.5, ['grandmother:3,5.3', 'grandmother:0.4,4.4', 'grandmother:0,2.8', 'grandmother:0,-0.75', 'grandmother:-0.33,-1.35'], 0.75], [31, ['grandmother:-0.36,-2.3'], 0.36], [36, ['grandmother:-0.42,-1.25', 'grandmother:-0.4,-0.8', 'grandmother:0.3,-0.82', 'grandmother:1.7,-0.86', 'grandmother:2.4,-1.2', 'grandmother:2.62,-1.9', 'grandmother:3.05,-2.4'], 0.52]],
  zoom: [[8.5, 0.24, 0.25], [13, 0, 0.6], [49.5, 0.3, 0.2]], cut: 56,
};

/** The walk round. */
const main = {
  lamp: { at: [33, 35], seconds: 9, clock: 30, age: 0, look: [[0, 0, { to: [1.25, 0.05] }], [2, 6, { to: [1.36, 0.02] }]], go: [[-2, [[10, 42]], 0.6]] },
  porch: { at: [-46, 27], seconds: 7, clock: 60, look: [[0, 0, 'candles:-9,0,3'], [1, 5.5, 'candles:0,0,3']], go: [[-2, ['candles:-1,14'], 0.45]] },
  figures: { at: 'show:-10,9.5', seconds: 7, clock: 75, look: [[0, 0, 'show:-7.5,3,0.7'], [1.6, 5.4, 'show:-1,0,2.6']], go: [[-1, ['show:-7,9.5'], 0.35]] },
  phone: { at: [28, 18], seconds: 8, clock: 95, look: [[0, 0, [38.5, 12.5, 1.5]]], zoom: [[1.5, 0.4, 0.35]] },
  swing: { at: [12, -13], seconds: 8, clock: 110, look: [[0, 0, [21, -20.5, 1.3]]], go: [[-2, [[15, -15.5]], 0.35]] },
  pond: { at: [-37, 15.5], seconds: 9, clock: 130, look: [[0, 0, [8, 8, 4.2]]], go: [[-1, [[-27, 16]], 0.45]] },
  tree: { at: [-2, 13], seconds: 8, clock: 150, look: [[0, 0, [8.5, 8, 2.2]], [1, 6.5, [8.5, 8, 9.5]]], go: [[-1, [[1.5, 11.2]], 0.35]] },
  woods: { at: [104, 8], seconds: 9, clock: 170, look: [[0, 0, { to: [1.5, 0.0] }]], go: [[-2, [[88, 6]], 0.65]] },
  door: { at: 'ladder:4.6,26.5', seconds: 13, clock: 200, look: [[0, 0, 'ladder:0,0,1.8']], zoom: [[3, 0.62, 0.32]] },
};

/** Rooms somebody has just left. */
const windows = {
  w_kids: { at: 'kids:3.2,9', seconds: 8, clock: 30, age: 0, look: [[0, 0, 'kids:4,0,1.6'], [2, 4, 'kids:5.3,-3,1.6']], zoom: [[2, 0.42, 0.4]] },
  w_couple: { at: 'couple:3.4,6', seconds: 7, clock: 50, look: [[0, 0, 'couple:4.1,0,1.5']], go: [[-1, ['couple:3.9,2.4'], 0.4]] },
  w_icicles: { at: 'icicles:-3.6,5', seconds: 7, clock: 70, look: [[0, 0, 'icicles:-4.2,0,1.6'], [1, 6, 'icicles:-3.6,-1,1.5']], go: [[-1, ['icicles:-4.4,2'], 0.35]] },
  w_blue: { at: 'blue:0.8,7', seconds: 7, clock: 90, look: [[0, 0, 'blue:3.3,0,1.5'], [1.5, 5, 'blue:3.9,0,1.25']], zoom: [[1.5, 0.27, 0.27]] },
  w_party: { at: 'party:2.4,6', seconds: 7, clock: 110, look: [[0, 0, 'party:3.8,0,1.5']], go: [[-1, ['party:3.6,2.2'], 0.4]] },
  w_grandmother: { at: 'grandmother:1.5,6.5', seconds: 7, clock: 130, look: [[0, 0, 'grandmother:3.2,0,1.7']], zoom: [[1.5, 0.35, 0.35]] },
  w_dinner: { at: 'dinner:-2.8,5', seconds: 8, clock: 150, look: [[0, 0, 'dinner:-3,0,1.9']], go: [[-1, ['dinner:-2.9,2'], 0.35]] },
  w_dark: { at: 'dark:0.5,14', seconds: 12, clock: 170, look: [[0, 0, 'dark:1.5,0,1.8'], [2, 5, 'dark:2.9,0,1.9']], zoom: [[2.5, 0.4, 0.35]], timer: 8.5 },
};

/** The street goes dark, something passes over, and the lights come back house by house, the tree and its image in the ice among the last. */
const power = {
  at: [-33, 14.5], seconds: 42, clock: 30, age: 0.6, cut: 7, haste: 0.74, omen: 7.5,
  look: [[0, 0, [8, 8, 4]], [12, 14.8, { to: [-1.45, 0.88] }], [23.5, 26.5, [8, 8, 3.2]]], zoom: [[29, 0.07, 0.08]],
};

export const takes = { home, visit, power, ...main, ...windows };

const POST = [2160, 2700];
/** For the wall: what eyes would have seen, at 4K. Those cut for a phone say so. */
export const stills = {
  pond: { at: [-34, 14.8], to: [6, 9, 4.6], fov: 32, stops: 0.14 },
  lamp: { at: [28, 36.5], to: { to: [1.27, 0.07] }, fov: 38, stops: 0.1 },
  ladder: { at: 'ladder:4.2,20', to: 'ladder:0.6,0,2', fov: 30, stops: 0.1 },
  open: { at: 'ladder:0.9,5.2', to: 'ladder:-0.7,0,1.75', fov: 38 },
  living: { at: 'ladder:0.2,-2.2', to: 'ladder:-3.6,-2.3,1.45', fov: 52 },
  prints: { at: 'ladder:0,-0.4', to: 'ladder:-0.1,-2.6,0.75', fov: 50 },
  figures: { at: 'show:-8.5,10.5', to: 'show:-3,0,2', fov: 40 },
  phone: { at: [30, 17.3], to: [40, 11.5, 1.9], fov: 34, stops: 0.14 },
  coat: { at: 'blue:1.6,7.5', to: 'blue:3.4,0,1.7', fov: 34, stops: 0.1 },
  icicles: { at: 'icicles:-2.5,15', to: 'icicles:-0.5,0,2.6', fov: 34 },
  snowman: { at: 'kids:2.2,12.5', to: 'kids:3.2,0,1.9', fov: 34 },
  porch: { at: 'candles:3,17', to: 'candles:0.5,0,3', fov: 32, stops: 0.1 },
  woods: { at: [101, 8.2], to: { to: [1.5, 0.05] }, fov: 34, stops: 0.14 },
  swing: { at: [13.5, -13.5], to: [23, -23, 1.9], fov: 36, stops: 0.1 },
  party: { at: 'party:3,3.4', to: 'party:3.8,0,1.6', fov: 40 },
  tree: { at: [-3.5, 13.5], to: [8.5, 8, 6.4], fov: 58, stops: 0.1, size: POST },
  street: { at: [19, 41], to: [3, 38, 4.6], fov: 44, size: POST },
  door: { at: 'ladder:0.5,7.5', to: 'ladder:0,0,2.0', fov: 40, size: POST },
};
