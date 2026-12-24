import { CHORDS, type Chord, FRAGMENTS, type Fragment, steps } from './carols';
import hall from './hall.worklet.js?url&no-inline';
import { Dial, type Row, type Shelf, clamp, db, smooth } from './shelf';

/** Where one stands, as the music understands it: how near the great tree, how deep in the woods, each 0 to 1. */
export interface Mood { tree: number; woods: number }

const AHEAD = 0.25;
const LEVEL = db(-1);
/** MIDI notes of the key note: where the bells play, and the low one the pad stands on. */
const HIGH = 77, LOW = 41;
/** Keys it may drift to, in semitones, a few minutes apart. */
const KEYS = [0, -4, -2, 3, -5];

interface Touch { loud: number; tone: number; wet: number; pan: number; rise?: number }

/**
 * A celesta and a low, warm pad, trying to remember carols. It has a bar of one, loses it, waits, and finds a bar of another. In the open street it is
 * a single line; under the great tree the harmony fills in below; in the woods there is one note, and after a long while one more. It stops dead with
 * the power, and when the lights are back it begins again as if it had never known anything.
 */
export class Music {
  /** What must be loaded before it can play, besides its recordings. */
  static prepare(ctx: BaseAudioContext): Promise<void> { return ctx.audioWorklet.addModule(hall); }

  /** Asked for; `sounding` when it really plays. */
  on = false;
  private bus: GainNode;
  private pad: GainNode;
  private room: { send: GainNode; hall: AudioWorkletNode } | null = null;
  private level: Dial;
  private under: Dial;
  private live = new Set<AudioBufferSourceNode>();
  private silentAt = 0;
  private struck = false;
  private strokes = new Set<GainNode>();
  private bows: { note: number; at: number }[] = [];
  private chord: Chord = 'home';
  private phraseAt = 0;
  private turn: { to: Chord; at: number } | null = null;
  private lately: Fragment[] = [];
  private key = 0;
  private keyAt = 0;
  private began = 0;
  private mood: Mood = { tree: 0, woods: 0 };

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    this.bus = ctx.createGain(); this.pad = ctx.createGain();
    this.bus.gain.value = 0;
    this.pad.connect(this.bus);
    this.level = new Dial(this.bus.gain, 1.7); this.under = new Dial(this.pad.gain, 2.5);
    this.level.set(0, ctx.currentTime);
  }

  get sounding(): boolean { return this.room !== null && this.on && !this.struck; }

  play(on: boolean): void {
    if (on === this.on) return;
    this.on = on;
    const now = this.ctx.currentTime;
    if (this.struck) return;
    if (on) this.begin(now, 4.5); else { this.level.set(0, now); this.silentAt = now + 12; }
  }

  /** The power goes: not a tail, not an echo. */
  cut(): void {
    if (this.struck) return;
    this.struck = true;
    const now = this.ctx.currentTime;
    this.bus.gain.cancelAndHoldAtTime?.(now);
    this.level.jump(0, now, 0.012);
    this.silentAt = now + 0.3;
  }

  /** There is light again. */
  back(): void {
    if (!this.struck) return;
    this.struck = false;
    if (this.on) this.begin(this.ctx.currentTime, 7);
  }

  private begin(now: number, wait: number): void {
    this.level.set(LEVEL, now);
    // Turned back on before it had died away: it just swells again.
    if (this.room && now < this.silentAt) return;
    this.clear();
    this.bus.connect(this.out);
    const send = this.ctx.createGain(), room = new AudioWorkletNode(this.ctx, 'hall', { outputChannelCount: [2] });
    send.connect(room).connect(this.bus);
    this.room = { send, hall: room };
    this.began = now;
    this.keyAt = now + 150 + 90 * this.random();
    this.lately = [];
    this.turn = null;
    this.lay('home', now + 0.1);
    this.phraseAt = now + wait;
  }

  private clear(): void {
    for (const s of this.live) s.stop();
    this.live.clear(); this.strokes.clear();
    this.bows = [];
    this.room?.send.disconnect(); this.room?.hall.disconnect();
    // Told to end, or it would run on unheard.
    this.room?.hall.port.postMessage('end');
    this.room = null;
    this.bus.disconnect();
  }

  private spread(by: number): number { return 1 + (this.random() - 0.5) * 2 * by; }

  /** One note from the recording nearest to `lift` above it, or below it when that is negative: a bar struck for a lower note than it is played at has a shorter, smaller voice. */
  private sound(row: Row, note: number, when: number, lift: number, touch: Touch, to: AudioNode): { source: AudioBufferSourceNode; gain: GainNode; length: number } {
    const { ctx } = this, cuts = this.shelf.cuts(row);
    const cut = cuts.reduce((best, c) => (Math.abs(c.midi! - note - lift) < Math.abs(best.midi! - note - lift) ? c : best));
    const source = this.shelf.source(ctx, row), tone = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), send = ctx.createGain();
    const rate = 2 ** ((note - cut.midi!) / 12), length = cut.for / rate;
    source.playbackRate.value = rate;
    tone.frequency.value = touch.tone; tone.Q.value = 0.3;
    pan.pan.value = touch.pan; send.gain.value = touch.wet;
    gain.gain.setValueAtTime(touch.rise ? 0 : touch.loud, when);
    if (touch.rise) gain.gain.linearRampToValueAtTime(touch.loud, when + touch.rise);
    source.connect(tone).connect(gain).connect(pan);
    pan.connect(to); pan.connect(send).connect(this.room!.send);
    this.live.add(source);
    source.onended = () => { for (const node of [source, tone, gain, pan, send]) node.disconnect(); this.live.delete(source); };
    source.start(when, cut.at, cut.for);
    return { source, gain, length };
  }

  /** Vibraphone bars played an octave up: small steel, a felt hammer, a wooden box. */
  private bell(note: number, when: number, loud: number, far = 0): void {
    this.sound('celesta', note + this.key, when, -11, { loud: loud * 0.42, tone: 1500 + 3600 * loud, wet: 0.42 + 0.5 * far, pan: clamp((note - HIGH - 4) / 45, -0.28, 0.28) }, this.bus);
  }

  /** The pad moves to another harmony: what is held sinks away under what comes up. */
  private lay(chord: Chord, when: number): void {
    this.chord = chord;
    for (const g of this.strokes) { g.gain.cancelAndHoldAtTime?.(when); g.gain.setTargetAtTime(0, when, 1.9); }
    this.strokes.clear();
    this.bows = CHORDS[chord].map((n, i) => ({ note: LOW + n, at: when + i * 0.7 * this.random() }));
  }

  private bow(b: { note: number; at: number }, when: number): void {
    const low = b.note < 47, loud = (low ? 0.2 : 0.115) * this.spread(0.2);
    // Two octaves under the recording: each stroke takes the better part of a minute.
    const { source, gain, length } = this.sound('bowed', b.note + this.key, when, 24, { loud, tone: low ? 330 : 620 + 300 * this.mood.tree, wet: 0.55, pan: (this.random() - 0.5) * 0.8, rise: 2.8 }, this.pad);
    this.strokes.add(gain);
    source.addEventListener('ended', () => this.strokes.delete(gain));
    b.at = when + length * (0.5 + 0.12 * this.random());
  }

  /** In the woods: one note of the harmony, low and by itself. */
  private lone(when: number): number {
    const { random } = this, notes = CHORDS[this.chord].slice(1), note = LOW + 24 + notes[Math.floor(random() * notes.length)];
    this.bell(note, when, 0.5 * this.spread(0.15), 1);
    if (random() < 0.35) this.turn = { to: (['home', 'dark', 'below', 'near'] as const)[Math.floor(random() * 4)], at: when + 5 };
    return when + 9 + 9 * random();
  }

  /** A bar of something. */
  private phrase(when: number): number {
    const { random, mood } = this;
    if (random() < smooth(0.35, 0.7, mood.woods)) return this.lone(when);
    const rest = FRAGMENTS.filter((x) => !this.lately.includes(x));
    // It leans to what may follow from where the pad lies.
    const fits = rest.filter((x) => x.on === this.chord), fragment = fits.length && random() < 0.55 ? fits[Math.floor(random() * fits.length)] : rest[Math.floor(random() * rest.length)];
    this.lately.push(fragment);
    if (this.lately.length > 8) this.lately.shift();
    const { notes, beat, on, then, least } = fragment, full = smooth(0.15, 0.9, mood.tree) * (1 - mood.woods);
    // Seldom all of it.
    const until = random() < 0.25 + 0.35 * full ? notes.length : Math.min(notes.length, least + Math.floor(random() * (notes.length - least + 1)));
    if (on !== this.chord) this.lay(on, when - 0.2);
    let t = when, slow = beat * (1.08 + 0.12 * random() - 0.1 * full);
    const strong = 0.5 + 0.08 * full;
    for (let i = 0; i < until; i++) {
      const [n, beats] = notes[i], end = i === until - 1, late = until < notes.length ? smooth(until - 3, until, i) : 0;
      // Towards where it is lost it slows, and the last note is hardly touched.
      const loud = strong * this.spread(0.14) * (beats >= 1.5 ? 1.04 : 0.86) * (1 - 0.35 * late), note = HIGH + n;
      this.bell(note, t, loud, 0.3 * late);
      if (full > 0 && beats >= 1 && random() < 0.75 * full) this.bell(HIGH + steps(n, random() < 0.7 ? -2 : -5), t + 0.012 + 0.03 * random(), loud * 0.55);
      if (full > 0.3 && i === 0) this.bell(LOW + 12 + CHORDS[on][0], t + 0.02, 0.38 * full);
      if (full > 0.4 && end) this.bell(LOW + 24 + CHORDS[then][1], t + 0.35 + 0.2 * random(), 0.3 * full);
      slow *= 1 + 0.12 * late;
      t += beats * slow * this.spread(0.035) * (end ? 0.6 : 1);
    }
    if (then !== on && until > notes.length * 0.6) this.turn = { to: then, at: t };
    // As if to make sure: its first notes again, higher and further away.
    if (random() < 0.16 + 0.1 * full) for (let i = 0, at = t + 1.6; i < Math.min(least, 3); at += notes[i][1] * slow * 1.15, i++) this.bell(HIGH + 12 + notes[i][0], at, 0.24, 1);
    // Minutes of remembering more, and minutes of hardly anything.
    const tide = 0.5 - 0.5 * Math.cos((2 * Math.PI * (when - this.began + 30)) / 190);
    return t + (3.6 + 8 * random()) * (1.5 - 0.7 * tide) * (1 - 0.35 * full) * (1 + 1.2 * mood.woods);
  }

  update(now: number, mood: Mood): void {
    this.mood = mood;
    if (!this.room) return;
    if (!this.on || this.struck) { if (now > this.silentAt) this.clear(); return; }
    this.under.set((0.62 + 0.55 * mood.tree) * (1 - 0.8 * mood.woods), now);
    const until = now + AHEAD;
    if (this.turn && this.turn.at < until) { this.lay(this.turn.to, Math.max(this.turn.at, now + 0.02)); this.turn = null; }
    if (this.keyAt < until && this.phraseAt > now + 2.5 && !this.turn) {
      // Between two fragments, with the pad: nothing old is left to clash with it.
      const others = KEYS.filter((k) => k !== this.key);
      this.key = others[Math.floor(this.random() * others.length)];
      this.keyAt = now + 150 + 120 * this.random();
      this.lay('home', now + 0.05);
      this.phraseAt = Math.max(this.phraseAt, now + 5.5);
    }
    for (const b of this.bows) if (b.at < until) this.bow(b, Math.max(b.at, now + 0.02));
    if (this.phraseAt < until) this.phraseAt = this.phrase(Math.max(this.phraseAt, now + 0.22));
  }

  stop(): void { this.clear(); }
}
