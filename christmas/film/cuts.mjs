// How the takes of takes.mjs are put together: [take, from, to] in seconds. `music` starts the tune so many seconds in; `frame` lays the picture between black bars.
export const cuts = {
  // Full screen, with the tune.
  'christmas-eve': { shape: 'wide', music: 0, shots: [['lamp', 0, 8.2], ['figures', 0, 6.4], ['porch', 0, 6.2], ['phone', 0, 7], ['pond', 0, 7], ['swing', 0.5, 7.3], ['tree', 0.4, 7.6], ['woods', 0.5, 8], ['door', 1.5, 13]] },
  'power-cut': { shape: 'wide', shots: [['power', 0, 42]] },
  // 4:3, as it was.
  'nobody-home': { shape: 'tape', shots: [['home', 0, 52.5]] },
  'waiting-up': { shape: 'tape', shots: [['visit', 0, 57.5]] },
  windows: { shape: 'tape', shots: [['w_kids', 0, 6.6], ['w_couple', 0.5, 6.3], ['w_blue', 0, 6.4], ['w_party', 1, 6.4], ['w_icicles', 1, 7], ['w_dinner', 1.5, 7.2], ['w_dark', 1, 12]] },
  // For a phone, all of its screen.
  'christmas-eve-vertical': { shape: 'tall', music: 0, shots: [['lamp', 0, 6], ['figures', 0, 4.8], ['tree', 0.6, 6.8], ['w_kids', 1.5, 6.3], ['pond', 1, 6.5], ['door', 3, 12.5]] },
  'power-cut-vertical': { shape: 'tall', shots: [['power', 4.4, 42]] },
};
