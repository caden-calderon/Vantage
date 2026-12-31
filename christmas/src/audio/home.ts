import { Indoors } from './indoors';
import { type Answer, EARS, type House, Rooms, type Where, stair } from './open';
import { loop } from './outdoors';
import { type Air, type Bearing, type Source, type Threshold, round } from './place';
import { Deck, Dial, type Shelf, clamp, db, grains, release, smooth } from './shelf';
import type { Listener } from './soundscape';
import type { Surface, Tread } from './steps';
import { type Lot, into } from './stories';

/**
 * The furnace in its cupboard. Now and then a relay falls to, the gas lights with a soft whoomp, and when it is warm enough the fan comes on in every room;
 * the sheet metal in the walls ticks as it stretches, and again, longer, when it is left to cool.
 */
export class Blower extends Indoors {
  private fan: AudioBufferSourceNode;
  private much: GainNode;
  private fanned: { much: Dial; rate: Dial };
  private ticks: Deck<number>;
  private thuds: Deck<number>;
  private state: 'cold' | 'lit' | 'blowing' = 'cold';
  private due: number;
  private tick = Infinity;
  /** Until when metal is still changing its size, and how long that takes. */
  private settles = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 17);
    this.base = -34; this.close = -15; this.wall = [160, 200, 500, 700];
    // Without its motor the wheel in it goes on for a while.
    this.ends = 1.4;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.fan = loop(ctx, shelf, 'blower', 0.7, random());
    this.fan.connect(this.much).connect(this.input);
    this.fanned = { much: new Dial(this.much.gain, 1.3), rate: new Dial(this.fan.playbackRate, 1.4) };
    this.fanned.much.set(0, ctx.currentTime); this.fanned.rate.set(0.7, ctx.currentTime);
    this.ticks = new Deck([0, 1, 2, 3, 4, 5, 6, 7, 8], random); this.thuds = new Deck([9, 10, 11], random);
    this.due = ctx.currentTime + 14 + 30 * random();
  }

  /** The air in the ducts carries it round corners. */
  protected override heard(air: Air) { const h = super.heard(air); return air.home ? { ...h, loud: h.loud * (1 + 0.6 * air.home.apart * air.home.within) } : h; }

  private blow(on: boolean, now: number): void { this.fanned.much.set(on ? 1 : 0, now); this.fanned.rate.set(on ? 1 : 0.7, now); }

  protected run({ now, up }: Air): void {
    const { random } = this;
    if (up <= 0) { if (this.state !== 'cold') this.blow(false, now); this.state = 'cold'; this.due = now + 20 + 25 * random(); return; }
    if (now >= this.due) {
      if (this.state === 'cold') {
        this.state = 'lit'; this.due = now + 7 + 3 * random();
        this.cut1(this.shelf, 'power', this.shelf.cuts('power').findIndex((c) => c.what === 'relay'), now + 0.05, 0.2, 1.5);
        // The burner takes: a breath of flame in a tin box.
        this.cut1(this.shelf, 'duct', this.thuds.draw(), now + 1.6, 0.9, 0.52);
        this.settles = now + 40;
      } else if (this.state === 'lit') { this.state = 'blowing'; this.due = now + 65 + 60 * random(); this.blow(true, now); this.tick = now + 2; this.settles = now + 34; }
      else { this.state = 'cold'; this.due = now + 80 + 110 * random(); this.blow(false, now); this.tick = now + 3; this.settles = now + 55; }
    }
    if (now < this.tick) return;
    const left = clamp((this.settles - now) / 45);
    if (left <= 0) { this.tick = Infinity; return; }
    const thud = random() < 0.09;
    this.cut1(this.shelf, 'duct', (thud ? this.thuds : this.ticks).draw(), now + 0.02, (thud ? 1.2 : 0.75) * (0.25 + 0.75 * random()) * (0.4 + 0.6 * left), 0.8 + 0.35 * random());
    this.tick = now + (0.35 + 3.2 * random() ** 2) / (0.3 + left);
  }

  override stop(): void { this.fan.stop(); this.fan.disconnect(); this.much.disconnect(); super.stop(); }
}

/**
 * The television in the living room, still plugged into the camcorder. Nobody talks on it. It gives back what the camcorder's microphone hears, out of a loudspeaker the size of a saucer:
 * one's own steps on the carpet, one's own breath, and under them the tape going round.
 */
export class Feed extends Indoors {
  private drum: AudioBufferSourceNode;
  private low: GainNode;
  private ear: GainNode;
  private tin: BiquadFilterNode;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, private mike: AudioNode, random: () => number) {
    super(ctx, out, source, 13);
    this.base = -30; this.close = -9; this.wall = [290, 800, 1300, 2400]; this.rise = 0.4;
    this.drum = loop(ctx, shelf, 'drum', 1, random());
    this.low = ctx.createGain(); this.low.gain.value = db(-15);
    this.ear = ctx.createGain(); this.ear.gain.value = db(-1);
    this.tin = ctx.createBiquadFilter(); this.tin.type = 'bandpass'; this.tin.frequency.value = 1100; this.tin.Q.value = 0.55;
    this.drum.connect(this.low).connect(this.tin); mike.connect(this.ear).connect(this.tin);
    this.tin.connect(this.input);
  }

  protected run(): void { /* as long as it is on */ }
  override stop(): void { this.drum.stop(); this.mike.disconnect(this.ear); for (const n of [this.drum, this.low, this.ear, this.tin]) n.disconnect(); super.stop(); }
}

/** The strings on the tree. Every filament sings with the mains, far too softly to hear, but there are two hundred of them. */
export class Strings extends Indoors {
  private wire: OscillatorNode;

  constructor(ctx: BaseAudioContext, out: AudioNode, source: Source) {
    super(ctx, out, source, 6);
    this.base = -66; this.close = -55; this.wall = [300, 300, 900, 900];
    this.wire = ctx.createOscillator();
    const partials = Float32Array.from({ length: 40 }, (_, n) => (n === 0 ? 0 : (n % 2 ? 1 : 0.55) * n ** -0.7 * (n % 3 ? 1 : -1)));
    this.wire.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(partials.length), partials));
    this.wire.frequency.value = 120;
    this.wire.connect(this.input);
    this.wire.start();
  }

  protected run(): void { /* as long as there is power */ }
  override stop(): void { this.wire.stop(); this.wire.disconnect(); super.stop(); }
}

/** The night feeling its way in past the open door. */
export class Draft extends Indoors {
  private wind: AudioBufferSourceNode;
  private much: GainNode;
  private dial: Dial;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, out, source, 8);
    this.base = -60; this.close = -12; this.mains = false;
    this.much = ctx.createGain(); this.much.gain.value = 0;
    this.wind = loop(ctx, shelf, 'draft', 0.86, random());
    this.wind.connect(this.much).connect(this.input);
    this.dial = new Dial(this.much.gain, 0.7);
  }

  /** From the step one stands in the wind itself. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * (air.home?.within ?? 0) }; }
  protected run({ now, gust }: Air): void { this.dial.set(clamp((gust - 0.35) / 1.1, 0.06, 1) ** 1.5, now); }
  override stop(): void { this.wind.stop(); this.wind.disconnect(); this.much.disconnect(); super.stop(); }
}

/** For what stands in a house at the other end of the street. */
const AWAY: Threshold = { within: 0, ajar: 0, apart: 0 };

/**
 * The walls of a house one can walk into, of whichever is nearest. Whatever is out there comes in dulled through them, and clearer by the open front door; what sounds in here gets the short, soft answer of rooms
 * full of carpet and curtains, or a longer one where nothing hangs. In the cold the frame lets go of itself with a crack every so often.
 */
export class Home {
  /** Everything that stands in such a house goes here. */
  readonly input: GainNode;
  /** And whatever of it speaks: it has two ears' worth of direction already, which the camcorder leaves it. */
  readonly voices: GainNode;
  /** 0 outside to 1 inside. */
  within = 0;
  private at: Threshold = { within: 0, ajar: 0, apart: 0 };
  private nodes: AudioNode[] = [];
  private dials: Record<'open' | 'walls' | 'dull' | 'door' | 'tone' | 'pan' | 'room' | 'boots' | 'bare' | 'heels', Dial>;
  /** What answers in rooms full of cloth, and in bare ones. */
  private soft: ConvolverNode;
  private hard: ConvolverNode;
  /** Until when each of them is to be heard: 0 for not at all. */
  private answers: { node: ConvolverNode; hard: boolean; until: number }[];
  private made = new Map<Answer, AudioBuffer>();
  private answering = false;
  /** What lets the world in: only there while one is inside, since all of it costs something. */
  private ways: AudioNode[];
  private creaks: Deck<number>;
  private crack: number;
  private here: [right: number, back: number, up: number] = [0, 0, 0];
  private houses: { lot: Lot; rooms: Rooms }[];
  /** The nearest of them, and the room in it. */
  private now: { lot: Lot; rooms: Rooms } | undefined;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, readonly near: AudioNode, private world: AudioNode, private inside: Map<Source, Lot>, houses: [Lot, House][], private tile: readonly [number, number], private random: () => number, clear: AudioNode = out) {
    this.houses = houses.map(([lot, house]) => ({ lot, rooms: new Rooms(house) }));
    const keep = <T extends AudioNode>(n: T): T => { this.nodes.push(n); return n; }, gain = (v = 0) => { const g = keep(ctx.createGain()); g.gain.value = v; return g; };
    const lowpass = (f: number, q = 0.4) => { const l = keep(ctx.createBiquadFilter()); l.type = 'lowpass'; l.frequency.value = f; l.Q.value = q; return l; };
    this.input = gain(1);
    this.input.connect(out);
    this.voices = gain(1); this.voices.connect(clear);
    const open = gain(1), walls = gain(), door = gain(), tone = lowpass(3000), pan = keep(ctx.createStereoPanner());
    world.connect(open).connect(out);
    const brick = lowpass(330);
    brick.connect(walls).connect(out);
    // A doorway is one place, not a sky all round.
    door.channelCount = 1; door.channelCountMode = 'explicit';
    door.connect(tone).connect(pan).connect(out);
    this.ways = [brick, door];
    const send = gain(), boots = gain(), bare = gain(), heels = gain();
    this.soft = keep(ctx.createConvolver()); this.hard = keep(ctx.createConvolver());
    this.answers = [{ node: this.soft, hard: false, until: 0 }, { node: this.hard, hard: true, until: 0 }];
    this.input.connect(send); near.connect(boots); this.input.connect(bare); near.connect(heels);
    this.voices.connect(send); this.voices.connect(bare); send.connect(this.soft); boots.connect(this.soft); bare.connect(this.hard); heels.connect(this.hard);
    this.dials = { open: new Dial(open.gain, 0.12), walls: new Dial(walls.gain, 0.12), dull: new Dial(brick.frequency, 0.2, true), door: new Dial(door.gain, 0.15), tone: new Dial(tone.frequency, 0.15, true), pan: new Dial(pan.pan, 0.1), room: new Dial(send.gain, 0.1), boots: new Dial(boots.gain, 0.1), bare: new Dial(bare.gain, 0.1), heels: new Dial(heels.gain, 0.1) };
    this.dials.open.set(1, ctx.currentTime);
    for (const k of ['walls', 'door', 'room', 'boots', 'bare', 'heels'] as const) this.dials[k].set(0, ctx.currentTime);
    this.creaks = new Deck(shelf.cuts('creak').map((_, i) => i), random);
    this.crack = ctx.currentTime + 18;
    this.move(this.houses[0]);
  }

  /** Another house, and other rooms. */
  private move(to: Home['now']): void {
    this.now = to;
    if (!to) return;
    const { soft, hard } = to.rooms.house;
    this.soft.buffer = this.answer(soft);
    if (hard) this.hard.buffer = this.answer(hard);
  }

  /** The answer of a small furnished room: a few near walls, then a quarter of a second of nothing much, duller as it goes. A tiled one goes on for longer, and brighter. */
  private answer(how: Answer): AudioBuffer {
    const made = this.made.get(how);
    if (made) return made;
    const { ctx } = this, grain = grains(11), n = Math.round(ctx.sampleRate * how.long), b = ctx.createBuffer(2, n, ctx.sampleRate);
    for (let ear = 0; ear < 2; ear++) {
      const x = b.getChannelData(ear);
      let dull = 0;
      for (let i = 0; i < n; i++) {
        const t = i / ctx.sampleRate, open = how.open * Math.exp(-t / 0.06) + 0.05;
        dull += open * (grain() * Math.exp(-t / how.fades) * smooth(0.003, 0.012, t) - dull);
        x[i] = dull * (1 - i / n);
      }
      for (const [at, loud] of how.first) x[Math.round((at + ear * 0.0009) * ctx.sampleRate)] += loud * (1 + 0.2 * grain());
    }
    this.made.set(how, b);
    return b;
  }

  holds(s: Source): boolean { return this.inside.has(s); }
  /** Something that has only just begun to stand in a house, or no longer does. */
  adopt(s: Source, lot: Lot): void { this.inside.set(s, lot); }
  /** Something stands open now that was a wall. */
  opens(house: string, by: string): void { for (const { lot, rooms } of this.houses) if (lot.name === house) for (const w of rooms.house.ways ?? []) if (w.opens?.by === by) w.costs = w.opens.costs; }
  forget(s: Source): void { this.inside.delete(s); }

  /** Where these ears are against the house that something stands in, or nothing for what stands in none. */
  of(s: Source): Threshold | null {
    const lot = this.inside.get(s), { now, at } = this;
    if (!lot) return null;
    if (lot !== now?.lot) return AWAY;
    const { apart, far } = now.rooms.between(this.standing(), this.place(lot, s));
    at.apart = apart;
    // From outside it is as far again as to the door.
    at.far = far === undefined ? undefined : far + this.before();
    return at;
  }

  /** From where something in the house comes: out of the doorway it has found, unless that is right here. */
  seen(s: Source, at: Bearing, who: Listener): Bearing {
    const { now } = this, lot = this.inside.get(s);
    if (!lot || lot !== now?.lot) return at;
    // From outside it is the open door that speaks, as far as it lets anything out.
    const [r, b] = this.here, out = this.at.within < 0.5, door = this.standing(), from = out ? (door === this.here ? null : [door[0], b < 0.18 ? 0 : door[1]]) : now.rooms.between(this.here, this.place(lot, s)).from;
    if (!from) return at;
    const u = from[0] - r, v = from[1] - b, flat = Math.hypot(u, v), turned = smooth(0.1, 1.3, flat) * (out ? smooth(0, 0.35, this.at.ajar) : 1), c = Math.cos(who.yaw - lot.yaw), n = Math.sin(who.yaw - lot.yaw), away = Math.max(flat, 0.3);
    return { ...at, right: at.right + ((u * c + v * n) / away - at.right) * turned, ahead: at.ahead + ((v * c - u * n) / away - at.ahead) * turned };
  }

  private place(lot: Lot, s: Source): Where { return [...into(lot, round(s.x - lot.x, this.tile[0]), round(s.z - lot.z, this.tile[1])), s.y - lot.y - (this.now?.rooms.house.floor ?? 0)]; }
  /** The spot in the house from which one hears it: before the front door that is the door. */
  private standing(): Where {
    const { here, now } = this, house = now?.rooms.house;
    if (!house?.ways) return here;
    if (here[1] < 0.18) return [house.door[0], 0.18];
    const back = house.backs?.find((d) => here[1] > d[1] - 0.05);
    return back ? [back[0], back[1] - 0.2] : here;
  }
  private before(): number { const s = this.standing(); return Math.hypot(s[0] - this.here[0], s[1] - this.here[1]); }

  /** What a floor is made of there, as far as the plan knows. */
  floor(x: number, z: number): Surface {
    const { now, tile } = this;
    return now ? now.rooms.surface(...into(now.lot, round(x - now.lot.x, tile[0]), round(z - now.lot.z, tile[1])), this.here[2]) : 'snow';
  }

  /** How high the floor lay on which the last foot came down, over the ground floor; nothing since one came in. */
  private trod: number | null = null;

  /** A foot comes down in the house: what that does to the floor, and how far down or up it came. */
  tread(x: number, z: number): Tread | null {
    const { now } = this;
    if (!now || this.within < 0.02) { this.trod = null; return null; }
    const { rooms, lot } = now, [right, back] = into(lot, round(x - lot.x, this.tile[0]), round(z - lot.z, this.tile[1]));
    const { house } = rooms, up = this.here[2], on = back > 0 ? stair(house, right, back, up) : null, high = on ? on.tread.up : house.above && up > house.above - 0.4 ? house.above : 0, rise = this.trod === null ? 0 : high - this.trod;
    this.trod = high;
    return {
      loud: 0, rate: 1, ...house.tread, boards: !!house.boards, board: on ? on.tread.board ? { board: on.tread.board, how: 1.5 } : null : back > 0 ? rooms.board(right, back, up) : null,
      // Nobody comes further in one step: whoever does has been put there.
      rise: Math.abs(rise) < 0.6 ? rise : 0,
      // Under the lowest tread there is hardly any room, under the highest a cupboard. Where nobody knows the treads, the plan may still know the stairs.
      hollow: on ? (on.number - 0.5) / on.of : !house.flights && rooms.at(right, back, up, true) === 'stairs' ? 0.5 : undefined,
    };
  }

  update(who: Listener, now: number): void {
    const { dials, at, random } = this, w = clamp(this.within);
    if (this.houses.length > 1) {
      const off = ({ lot }: { lot: Lot }) => Math.hypot(round(lot.x - who.x, this.tile[0]), round(lot.z - who.z, this.tile[1])), near = this.houses.reduce((a, b) => (off(b) < off(a) ? b : a));
      if (near !== this.now) this.move(near);
    }
    at.within = w;
    // From where to where the door is.
    let off = 3, across = 0, past = 0, live = 0, dull = 330, walls = -7, roof = 0;
    const lot = this.now?.lot, rooms = this.now?.rooms, house = rooms?.house, soft = house?.soft ?? { room: -11, boots: -8 }, hard = house?.hard;
    if (lot && rooms && house) {
      const dx = round(lot.x - who.x, this.tile[0]), dz = round(lot.z - who.z, this.tile[1]);
      this.here = [...into(lot, -dx, -dz), house.above ? clamp(who.y - EARS - lot.y - house.floor, 0, house.above) : 0];
      const [r, b, up] = this.here, turn = who.yaw - lot.yaw;
      // Of its doors the one that lets most of the world in from here.
      const ways = [house.door, ...(house.backs ?? [])].map(([right, front]) => { const way = rooms.between(this.here, [right, front, EARS]), d = way.far ?? Math.hypot(right - r, front - b); return { right, front, way, lost: 14 * Math.log10(Math.max(d, 0.6)) + 4 * way.apart }; });
      const { right, front, way } = ways.reduce((a, z) => (z.lost < a.lost ? z : a)), u = right - r, v = front - b, [fu, fv] = way.from ? [way.from[0] - r, way.from[1] - b] : [u, v];
      off = Math.hypot(u, v); across = (fu * Math.cos(turn) + fv * Math.sin(turn)) / Math.max(Math.hypot(fu, fv), 0.4);
      const out = front > 1 ? -v : v;
      at.ajar = (front > 1 ? b > front - 0.5 : b < 0.5) ? smooth(8, 0.8, off) * (0.5 + 0.5 * smooth(-0.2, 0.7, out / Math.max(off, 0.3))) : 0;
      past = way.apart; off = way.far ?? off;
      live = house.rooms[rooms.at(r, b, up, true)].live;
      const through = ({ hz, loud, panes = [] }: House['shell']): [hz: number, loud: number] => {
        let f = hz, l = loud;
        for (const p of panes) { const near = smooth(2.8, 0.5, Math.hypot(p.at[0] - r, p.at[1] - b)); if (near > 0) { f *= (p.hz / hz) ** near; l += (p.loud - loud) * near; } }
        return [f, l];
      };
      [dull, walls] = through(house.shell);
      roof = house.above && house.attic ? smooth(0.4, 0.95, up / house.above) : 0;
      if (roof > 0) { const [f, l] = through(house.attic!); dull *= (f / dull) ** roof; walls += (l - walls) * roof; }
    }
    dials.open.set((1 - w) ** 1.5, now);
    dials.walls.set(db(walls) * w, now); dials.dull.set(dull, now);
    dials.door.set(w * db(-4 - 14 * Math.log10(Math.max(off, 0.6) / 0.6) - 4 * past), now);
    dials.tone.set((900 + 8000 * smooth(5, 0.4, off)) * 0.5 ** past, now);
    dials.pan.set(clamp(across * 0.7 * smooth(0.3, 1.8, off), -0.7, 0.7), now);
    // One kind of room at a time: two answers at once cost twice as much, and nobody hears the second.
    const bare = !!hard && live > 0.35, much = bare ? 0 : w, more = bare ? w * Math.sqrt(live) : 0;
    dials.room.set(much * db(soft.room), now); dials.boots.set(much * db(soft.boots), now);
    if (hard) { dials.bare.set(more * db(hard.room), now); dials.heels.set(more * db(hard.boots), now); }
    this.answers.forEach((r) => {
      // Where nothing answers any more, nothing is worked out.
      if ((r.hard ? more : much) > 0) { if (!r.until) r.node.connect(this.out); r.until = Infinity; }
      else if (r.until === Infinity) r.until = now + (w > 0 ? 1 : 0);
      if (r.until && now >= r.until) { r.node.disconnect(); r.until = 0; }
    });
    if (w > 0 !== this.answering) { this.answering = w > 0; for (const way of this.ways) if (this.answering) this.world.connect(way); else this.world.disconnect(way); }
    if (now < this.crack) return;
    // Rafters say it oftener than walls.
    this.crack = now + (22 + 50 * random()) * (1 - 0.45 * roof);
    if (w > 0.5 && this.shelf.has('creak')) this.let(now);
  }

  /** A nail or a beam, somewhere over the ceiling. */
  private let(now: number): void {
    const { ctx, shelf, random } = this, cut = shelf.cuts('creak')[this.creaks.draw()], source = shelf.source(ctx, 'creak'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner(), rate = 0.55 + 0.35 * random();
    source.playbackRate.value = rate; dull.type = 'lowpass'; dull.frequency.value = 500 + 900 * random(); dull.Q.value = 0.4; gain.gain.value = db(-15 - 9 * random()); pan.pan.value = 1.3 * (random() - 0.5);
    source.connect(dull).connect(gain).connect(pan).connect(this.input);
    release(source, dull, gain, pan);
    source.start(now + 0.03, cut.at, cut.for);
  }

  stop(): void { for (const n of this.nodes) n.disconnect(); }
}
