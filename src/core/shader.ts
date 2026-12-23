import { wgslFn } from 'three/tsl';
import type { Node } from 'three/webgpu';

/** A WGSL function callable as a node, with inputs by name. T is what it returns. */
export type Shader<T = 'vec4'> = (inputs: Record<string, unknown>) => Node<T>;

/** three's typings do not accept its own function nodes as includes or mixed inputs; this is the one place that is papered over. */
export function shader<T = 'vec4'>(code: string, includes: ((inputs: Record<string, unknown>) => unknown)[] = []): Shader<T> {
  return wgslFn(code, includes as never) as unknown as Shader<T>;
}
