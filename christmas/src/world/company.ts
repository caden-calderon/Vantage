import type { Vector3 } from 'three/webgpu';
import type { Step } from '../core/walker';
import { D, W, way } from './layout';

/** Metres somebody stays behind; how far to the side of one's own prints theirs run; and from one of their feet to the next. */
const BEHIND = 13, BESIDE = 0.66, PACE = 0.47;
/** How far one has to have gone in the heart of the woods first, and how far they come along, metres. */
const AFTER = 26, ALONG = 24;
/** Smaller than one's own. */
const SMALL = 0.74;

interface Foot { x: number; z: number; heading: number; left: boolean; size: number }

/**
 * Whoever turns round in the middle of the woods may find a second line of prints beside their own: smaller, coming along for a while, and then two feet side by side and nothing after them.
 * It happens once, behind one's back, and never where one is looking. Nobody is there.
 */
export class Company {
  private trail: { x: number; z: number; s: number }[] = [];
  private long = 0;
  /** Metres along the visitor's own way at which they last set a foot, and where they first did. */
  private at = -1;
  private from = -1;
  private left = false;
  private done = false;
  /** Whether there is anything of them to be seen yet. */
  private seen = false;

  constructor(private press: (f: Foot) => void) {}

  /** One's own foot came down; heart: 1 in the middle of the woods. */
  step(s: Step, heart: number): void {
    if (this.done) return;
    // Out among the lights again: whatever it was has not come along, and it starts over.
    if (heart < 0.3) { if (!this.seen) { this.trail.length = 0; this.long = 0; this.from = this.at = -1; } else this.leave(); return; }
    const last = this.trail.at(-1);
    if (last) this.long += Math.hypot(way(last.x, s.x, W), way(last.z, s.z, D));
    this.trail.push({ x: s.x, z: s.z, s: this.long });
  }

  private leave(): void { this.done = true; this.trail.length = 0; }

  /** ahead: which way the visitor looks. */
  update(eye: Vector3, ahead: Vector3): void {
    if (this.done || this.long < AFTER) return;
    // Whoever walks backwards never lets it come: then it has lost them.
    if (this.from >= 0 && this.long - this.at > 70) { if (this.seen) this.leave(); else this.from = this.at = this.long - BEHIND - 3; return; }
    if (this.from < 0) { this.from = this.at = this.long - BEHIND - 3; return; }
    while (this.at + PACE < this.long - BEHIND) {
      const s = this.at + PACE, i = this.trail.findIndex((q) => q.s >= s);
      if (i < 2 || i > this.trail.length - 3) return;
      // Over two steps either way, or their line would swing from foot to foot as one's own does.
      const a = this.trail[i - 2], b = this.trail[i + 2], c = this.trail[i - 1], d = this.trail[i], dx = way(a.x, b.x, W), dz = way(a.z, b.z, D), heading = Math.atan2(-dx, -dz), t = (s - c.s) / Math.max(1e-6, d.s - c.s);
      const x = c.x + way(c.x, d.x, W) * t, z = c.z + way(c.z, d.z, D) * t, end = s - this.from > ALONG;
      const foot = (left: boolean, on = 0) => {
        const off = BESIDE + 0.1 * Math.sin(s * 0.9) + (left ? -0.075 : 0.075);
        this.press({ x: x + Math.cos(heading) * off - Math.sin(heading) * on, z: z - Math.sin(heading) * off - Math.cos(heading) * on, heading, left, size: SMALL });
      };
      const ex = way(eye.x, x, W), ez = way(eye.z, z, D), far = Math.hypot(ex, ez);
      // Whoever looks round while it comes sees it standing still; it goes on when they do.
      if ((ex * ahead.x + ez * ahead.z) / Math.max(far, 0.1) > -0.1 || far < BEHIND * 0.6) return;
      this.at = s; this.seen = true;
      if (end) { foot(true); foot(false, 0.03); this.leave(); return; }
      this.left = !this.left;
      foot(this.left);
    }
  }
}
