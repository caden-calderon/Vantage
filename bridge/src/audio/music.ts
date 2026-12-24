import hall from './hall.worklet.js?url&no-inline';
import { LEVEL as AMBER, type Lean } from './lean';
import { Dial, type Row, type Shelf, clamp } from './shelf';

/**
 * Music without an end, for a bridge without one. A long-stringed zither says a few notes and waits; bowed strings hold
 * the harmony under it, each breath of the bow half a minute long; a felted piano marks where the harmony turns.
 * The tune keeps to five notes, C D F G A. What moves is the ground below them, so the same phrase is never in the same light.
 */
const SCALE = [0, 2, 5, 7, 9];
/** MIDI note of the nth step of the scale, counted from middle C. */
const pitch = (n: number) => 60 + 12 * Math.floor(n / 5) + SCALE[((n % 5) + 5) % 5];

/** Grounds: the bass, the notes the strings hold, which notes of the tune rest well on them, and where they may go next. */
const GROUNDS = [
  { bass: 38, held: [50, 57, 62], rest: [2, 9], next: [1, 1, 2, 3], warm: -0.2 },      // D: open, home
  { bass: 34, held: [53, 57, 50], rest: [2, 9, 5], next: [2, 4, 0], warm: 1 },      // B flat: the warm one
  { bass: 41, held: [53, 60, 57], rest: [0, 9, 5], next: [0, 4, 1], warm: 0.7 },      // F: gold
  { bass: 43, held: [50, 55, 57], rest: [2, 7, 9], next: [1, 0, 4], warm: -0.7 },      // G: nothing decided
  { bass: 36, held: [55, 60, 50], rest: [0, 7, 2], next: [2, 0, 3], warm: -1 },      // C: far off
];

/** Phrases as [steps from the first note, seconds until the next one]. */
const PHRASES: [number, number][][] = [
  [[0, 3]],
  [[0, 1.0], [1, 3]],
  [[1, 0.42], [2, 1.3], [0, 3]],
  [[0, 1.5], [2, 0.7], [1, 3]],
  [[4, 1.9], [3, 0.5], [2, 0.55], [0, 3.4]],
  [[0, 0.75], [0, 0.5], [2, 2.6]],
  [[2, 1.2], [1, 0.36], [2, 1.6], [-1, 3.2]],
  [[0, 0.5], [2, 0.55], [3, 1.7], [2, 0.8], [1, 3.4]],
  [[3, 2.3], [2, 1.2], [0, 3]],
];
/** Plucked while just touched halfway: bells, high and without weight. */
const BELLS: [number, number][][] = [[[0, 0.55], [2, 0.6], [4, 0.8], [5, 3]], [[5, 0.7], [3, 0.7], [2, 3]], [[0, 0.9], [4, 3]]];

const AHEAD = 0.25;
const LEVEL = 1.75;

interface Touch { loud: number; tone: number; wet: number; pan: number; rise?: number; hold?: number }

export class Music {
  /** What must be loaded before it can play, besides its recordings. */
  static prepare(ctx: BaseAudioContext): Promise<void> { return ctx.audioWorklet.addModule(hall); }

  on = false;
  private bus: GainNode;
  private room: { send: GainNode; hall: AudioWorkletNode } | null = null;
  private level: Dial;
  private sounding = new Set<AudioBufferSourceNode>();
  private silentAt = 0;
  private ground = 0;
  private turnAt = 0;
  private phraseAt = 0;
  private bows: { note: number; at: number }[] = [];
  private lately: { phrase: [number, number][]; from: number } | null = null;
  private began = 0;
  private lean: Lean = { ...AMBER };
  /** Semitones everything is moved by just now, and since when somewhere else has been asked for. */
  private key = 0;
  private asked = NaN;
  /** When the present phrase has died away. */
  private said = 0;
  private strokes = new Set<GainNode>();

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    this.bus = ctx.createGain();
    this.bus.gain.value = 0;
    this.level = new Dial(this.bus.gain, 1.7);
    this.level.set(0, ctx.currentTime);
  }

  play(on: boolean): void {
    if (on === this.on) return;
    this.on = on;
    const now = this.ctx.currentTime;
    this.level.set(on ? LEVEL : 0, now);
    if (!on) { this.silentAt = now + 14; return; }
    // Turned back on before it had died away: it just swells again.
    if (this.room && now < this.silentAt) return;
    this.clear();
    this.bus.connect(this.out);
    this.build();
    this.began = now;
    this.ground = 0;
    this.key = Math.round(this.lean.key);
    this.asked = NaN;
    this.enter(now + 0.1);
    this.phraseAt = now + 5.5;
  }

  private build(): void {
    const { ctx } = this, send = ctx.createGain(), hall = new AudioWorkletNode(ctx, 'hall', { outputChannelCount: [2] });
    send.connect(hall).connect(this.bus);
    this.room = { send, hall };
  }

  private clear(): void {
    for (const s of this.sounding) s.stop();
    this.sounding.clear();
    this.strokes.clear();
    this.bows = [];
    this.room?.send.disconnect(); this.room?.hall.disconnect();
    // Told to end, or it would run on unheard.
    this.room?.hall.port.postMessage('end');
    this.room = null;
    this.bus.disconnect();
  }

  private spread(by: number): number { return 1 + (this.random() - 0.5) * 2 * by; }
  private pick<T>(all: T[]): T { return all[Math.floor(this.random() * all.length)]; }

  /** One note from the recording nearest to `lift` above it, played slower: a longer, darker string than the one recorded. */
  private sound(row: Row, note: number, when: number, lift: number, touch: Touch): { source: AudioBufferSourceNode; gain: GainNode; length: number } {
    note += this.key;
    const { ctx } = this, cuts = this.shelf.cuts(row);
    const cut = cuts.reduce((best, c) => (Math.abs(c.midi! - note - lift) < Math.abs(best.midi! - note - lift) ? c : best));
    const source = this.shelf.source(ctx, row), tone = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), send = ctx.createGain();
    const rate = 2 ** ((note - cut.midi!) / 12), length = Math.min(cut.for / rate, touch.hold ?? 99);
    source.playbackRate.value = rate;
    tone.frequency.value = touch.tone * 2 ** (0.9 * this.lean.tone); tone.Q.value = 0.3;
    pan.pan.value = touch.pan; send.gain.value = touch.wet;
    gain.gain.setValueAtTime(touch.rise ? 0 : touch.loud, when);
    if (touch.rise) gain.gain.linearRampToValueAtTime(touch.loud, when + touch.rise);
    source.connect(tone).connect(gain).connect(pan);
    pan.connect(this.bus); pan.connect(send).connect(this.room!.send);
    this.sounding.add(source);
    source.onended = () => { for (const node of [source, tone, gain, pan, send]) node.disconnect(); this.sounding.delete(source); };
    source.start(when, cut.at, length * rate);
    return { source, gain, length };
  }

  /** The left hand on the string: sliding up into a note, trembling on it, sliding on to the next while it still rings. */
  private zither(note: number, when: number, loud: number, hand: { into?: number; on?: number; tremble?: boolean }): void {
    const { source, length } = this.sound('zither', note, when, 7 + Math.floor(this.random() * 3), { loud, tone: 1500 + 2600 * loud, wet: 0.5, pan: clamp((note - 58) / 60, -0.2, 0.2) });
    const { detune } = source;
    if (hand.into) {
      detune.setValueAtTime(-100 * hand.into, when);
      detune.setValueAtTime(-100 * hand.into, when + 0.07 + 0.05 * this.random());
      detune.linearRampToValueAtTime(0, when + 0.24 + 0.14 * this.random());
    } else detune.setValueAtTime(0, when);
    const settle = when + 0.55 + 0.3 * this.random();
    if (hand.tremble && length > 2.5) {
      const sway = 4.3 + this.random(), deep = 13 + 10 * this.random(), n = 48, curve = new Float32Array(n);
      for (let i = 0; i < n; i++) { const t = i / (n - 1); curve[i] = deep * Math.sin(2 * Math.PI * sway * 1.5 * t) * Math.sin(Math.PI * t) ** 1.2; }
      detune.setValueCurveAtTime(curve, settle, 1.5);
    } else if (hand.on && length > 3) {
      detune.setValueAtTime(0, settle + 0.35);
      detune.linearRampToValueAtTime(100 * hand.on, settle + 0.8);
    }
  }

  /** The ground turns: the piano touches the new bass, and the strings are handed new notes as each one's bow runs out. */
  private enter(when: number): void {
    const g = GROUNDS[this.ground];
    const press = (note: number, at: number, loud: number) => this.sound('piano', note, at, 0, { loud, tone: 420 + 700 * loud, wet: 0.5, pan: clamp((note - 55) / 70, -0.3, 0.3), rise: 0.012 });
    press(g.bass, when, 0.5);
    press(g.bass + (this.random() < 0.6 ? 12 : 19), when + 0.05 + 0.5 * this.random(), 0.3);
    if (this.random() < 0.6) press(g.held[1] + 12, when + 1.6 * this.spread(0.3), 0.2);
    this.bows = g.held.map((note, i) => ({ note, at: when + 0.2 + i * 2.6 * this.spread(0.3) }));
    this.bows.push({ note: g.bass + 12, at: when + 1 });
    this.turnAt = when + 30 + 18 * this.random();
  }

  private bow(b: { note: number; at: number }, when: number): void {
    // Two octaves below the recording, so one stroke takes four times as long.
    const low = b.note < 50, { source, gain, length } = this.sound('bowed', b.note, when, low ? 26 : 22, { loud: (low ? 0.19 : 0.13) * this.spread(0.2), tone: low ? 420 : 900, wet: 0.7, pan: (this.random() - 0.5) * 0.9, rise: 2.5 });
    this.strokes.add(gain);
    source.addEventListener('ended', () => this.strokes.delete(gain));
    b.at = when + length * (0.5 + 0.12 * this.random());
  }

  private phrase(when: number): number {
    const { random } = this, g = GROUNDS[this.ground];
    // Minutes of saying more, then minutes of saying hardly anything.
    const tide = 0.5 - 0.5 * Math.cos((2 * Math.PI * (when - this.began + 25)) / 215), bells = random() < 0.13;
    const again = !bells && this.lately && random() < 0.4;
    const phrase = again ? this.lately!.phrase : this.pick(bells ? BELLS : random() < 0.35 + 0.3 * (1 - tide) ? PHRASES.slice(0, 4) : PHRASES);
    // The last note comes to rest on the ground; the others follow from it.
    const last = phrase[phrase.length - 1][0], near = again ? this.lately!.from + this.pick([-1, 0, 1]) : this.pick([-5, -4, -3, -2, -1, 0, 1]);
    let from = near, best = 99;
    for (let n = near - 2; n <= near + 2; n++) {
      const off = (g.rest.includes((((pitch(n + last) % 12) + 12) % 12)) ? 0 : 5) + Math.abs(n - near);
      if (off < best) { best = off; from = n; }
    }
    if (!bells) this.lately = { phrase, from };
    let t = when;
    const slow = this.spread(0.12) * (1.12 - 0.15 * tide), strong = 0.36 + 0.2 * tide;
    phrase.forEach(([n, wait], i) => {
      const end = i === phrase.length - 1, note = pitch(from + n), loud = strong * this.spread(0.18) * (end ? 0.95 : i ? 0.85 : 1);
      if (bells) this.sound('zither', note + 12, t, 0, { loud: loud * 0.42, tone: 1500, wet: 0.95, pan: (random() - 0.5) * 0.5, rise: 0.006 });
      else {
        const held = wait > 1.1;
        this.zither(note, t, loud, { into: random() < (held ? 0.45 : 0.12) ? (random() < 0.7 ? 2 : 3) : 0, tremble: held && random() < 0.55, on: held && !end && random() < 0.35 ? pitch(from + n + 1) - note : 0 });
        // Now and then the open string an octave or so under it.
        if (end && random() < 0.4) this.zither(note - 12 > 48 ? note - 24 : note - 12, t + (random() < 0.5 ? 0.02 : -0.16 + 0.02), loud * 0.7, {});
      }
      t += wait * slow * this.spread(0.07) * (end ? 1 : 1 + (0.25 * i) / phrase.length);
    });
    // The piano sometimes answers with a single high note.
    if (!bells && random() < 0.3) {
      const answer = g.held[Math.floor(random() * g.held.length)] + 12;
      this.sound('piano', answer, t - 0.6 * random(), 0, { loud: 0.24, tone: 1000, wet: 0.9, pan: 0.25 - 0.5 * random(), rise: 0.012 });
    }
    this.said = t;
    return t + ((2 + 7 * random()) * (1.7 - 1.1 * tide)) / this.lean.density;
  }

  /** The next ground: any that may follow, sooner those the place leans to. */
  private follow(): number {
    const { next } = GROUNDS[this.ground], weight = (n: number) => Math.exp(1.6 * this.lean.warmth * GROUNDS[n].warm);
    let at = this.random() * next.reduce((sum, n) => sum + weight(n), 0);
    return next.find((n) => (at -= weight(n)) < 0) ?? next[0];
  }

  /**
   * Moves to another key, once the place has plainly settled on one. The strings let go of what they hold, and as that
   * dies away in the hall the next ground begins where the new key is: nothing old is left to clash with it, and it never falls silent.
   */
  private modulate(now: number, goal: number): void {
    const to = Math.round(goal);
    if (to === this.key || Math.abs(goal - to) > 0.12) { this.asked = NaN; return; }
    if (Number.isNaN(this.asked)) this.asked = now;
    // A phrase already begun is let finish.
    if (now - this.asked < 4 || now < this.said) return;
    for (const g of this.strokes) { g.gain.cancelAndHoldAtTime?.(now); g.gain.setTargetAtTime(0, now, 2.2); }
    this.key = to;
    this.asked = NaN;
    this.bows = [];
    this.lately = null;
    this.turnAt = now + 3.5;
    this.phraseAt = this.turnAt + 5 + 3 * this.random();
  }

  /** `lean` is where the sound is on its way to a place's mood, `key` where it is going. */
  update(now: number, lean: Lean, key: number): void {
    this.lean = lean;
    if (!this.room) return;
    if (!this.on) { if (now > this.silentAt) this.clear(); return; }
    this.modulate(now, key);
    const until = now + AHEAD;
    if (this.turnAt < until) { this.ground = this.follow(); this.enter(Math.max(this.turnAt, now + 0.02)); }
    for (const b of this.bows) if (b.at < until) this.bow(b, Math.max(b.at, now + 0.02));
    if (this.phraseAt < until) this.phraseAt = this.phrase(Math.max(this.phraseAt, now + 0.18));
  }

  stop(): void { this.clear(); }
}
