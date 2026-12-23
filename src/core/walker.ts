import { Vector3, type PerspectiveCamera } from 'three/webgpu';

export interface Ground {
  /** Height of the walking surface. */
  height(x: number, z: number): number;
  /** Clamp a position to where a body can stand, in place. */
  confine(p: Vector3): void;
  /** On ground without end, bring a far-off position back to an identical nearer one. */
  wrap?(p: Vector3): void;
}
export interface Step { x: number; z: number; heading: number; left: boolean }

const EYE = 1.62;
const WALK = 1.35;
const BRISK = 2.7;
const STRIDE = 0.72;

/** Free first-person walking: pointer lock, weighty acceleration, a gait that lands real steps. */
export class Walker {
  readonly position = new Vector3();
  readonly velocity = new Vector3();
  yaw = 0;
  pitch = 0;
  onStep: ((s: Step) => void) | null = null;
  private keys = new Set<string>();
  private travelled = 0;
  private steps = 0;
  private stop = new AbortController();

  constructor(private camera: PerspectiveCamera, private ground: Ground, element: HTMLElement) {
    camera.rotation.order = 'YXZ';
    const { signal } = this.stop;
    element.addEventListener('click', () => { void element.requestPointerLock(); }, { signal });
    document.addEventListener('mousemove', (e) => {
      if (document.pointerLockElement !== element) return;
      this.yaw -= e.movementX * 0.0019;
      this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch - e.movementY * 0.0019));
    }, { signal });
    document.addEventListener('keydown', (e) => this.keys.add(e.code), { signal });
    document.addEventListener('keyup', (e) => this.keys.delete(e.code), { signal });
    window.addEventListener('blur', () => this.keys.clear(), { signal });
  }

  place(x: number, z: number, yaw: number, pitch: number): void {
    this.position.set(x, 0, z);
    this.yaw = yaw;
    this.pitch = pitch;
    this.velocity.set(0, 0, 0);
    this.apply();
  }

  /** `auto` walks straight ahead without input, for timing and motion tests. */
  update(dt: number, auto = false): void {
    const on = (...c: string[]) => (c.some((k) => this.keys.has(k)) ? 1 : 0);
    let f = auto ? 1 : on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown');
    let r = on('KeyD', 'ArrowRight') - on('KeyA', 'ArrowLeft');
    const len = Math.hypot(f, r);
    if (len > 1) { f /= len; r /= len; }
    const speed = on('ShiftLeft', 'ShiftRight') ? BRISK : WALK;
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw);
    const k = 1 - Math.exp(-dt * 7);
    this.velocity.x += ((-s * f + c * r) * speed - this.velocity.x) * k;
    this.velocity.z += ((-c * f - s * r) * speed - this.velocity.z) * k;
    const bx = this.position.x, bz = this.position.z;
    this.position.x += this.velocity.x * dt;
    this.position.z += this.velocity.z * dt;
    this.ground.confine(this.position);
    this.travelled += Math.hypot(this.position.x - bx, this.position.z - bz);
    const landed = Math.floor(this.travelled / STRIDE);
    if (landed > this.steps) {
      this.steps = landed;
      const left = landed % 2 === 0;
      const heading = Math.atan2(-this.velocity.x, -this.velocity.z);
      const side = left ? -0.1 : 0.1;
      this.onStep?.({ x: this.position.x + Math.cos(heading) * side, z: this.position.z - Math.sin(heading) * side, heading, left });
    }
    this.ground.wrap?.(this.position);
    this.apply();
  }

  private apply(): void {
    const pace = Math.min(1, Math.hypot(this.velocity.x, this.velocity.z) / WALK);
    const phase = (this.travelled / STRIDE) * Math.PI;
    // Lowest as each foot lands, swaying once per two steps.
    const bob = (Math.abs(Math.sin(phase)) - 0.6) * 0.035 * pace;
    const sway = Math.sin(phase) * 0.014 * pace;
    const { x, z } = this.position;
    this.position.y = this.ground.height(x, z);
    this.camera.position.set(x + Math.cos(this.yaw) * sway, this.position.y + EYE + bob, z - Math.sin(this.yaw) * sway);
    this.camera.rotation.set(this.pitch, this.yaw, Math.sin(phase) * 0.0025 * pace);
  }

  dispose(): void { this.stop.abort(); }
}
