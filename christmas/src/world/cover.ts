import { Node, type NodeBuilder } from 'three/webgpu';
import { wgsl } from 'three/tsl';
import { shader } from '../core/shader';

/**
 * Every pixel of the solid world is made of four samples, but a shader that throws a pixel away throws all four, and whatever is cut out of a picture (needles, crumbs of snow) gets edges like stairs.
 * So shaders here say which of the four they cover: they clear bits of `cover`, and throw the pixel away only when none is left. SPOTS is where the samples lie, in pixels from the middle.
 */
export const covering = wgsl(`var<private> cover: u32 = 15u;
const SPOTS = array<vec2f, 4>(vec2f(-0.125, -0.375), vec2f(0.375, -0.125), vec2f(-0.375, 0.125), vec2f(0.125, 0.375));`);

/** Which samples of two levels draw a pixel while they change places: what the one leaves out the other covers, so there is no hole and no dots, but a fade in four steps, stirred. */
export const melts = shader<'uint'>(`
fn melts(pixel: vec2f, share: f32) -> u32 {
  if (share >= 1.0) { return 15u; }
  let pick = fract(52.9829189 * fract(dot(floor(pixel), vec2f(0.06711056, 0.00583715)))); let first = u32(pick * 16.0) % 4u;
  var own = 0u;
  for (var i = 0u; i < 4u; i++) { if ((f32(i) + fract(pick * 7.0)) * 0.25 < abs(share)) { own |= 1u << ((i * 3u + first) % 4u); } }
  return select(own, 15u & ~own, share < 0.0);
}`);

type Building = NodeBuilder & { getBuiltin(name: string, property: string, type: string, stage: string): string; getVarFromNode(node: Node, name: string | null, type: string): { name: string }; addLineFlowCode(code: string, node: Node): void };

/** The colour of a fragment whose shader has worked on `cover`: hands that on to the card. */
export class Covered extends Node {
  static get type(): string { return 'Covered'; }
  constructor(private colour: Node) { super('vec4'); }
  override generate(builder: NodeBuilder): string {
    const b = builder as Building, mine = b.getVarFromNode(this, null, 'vec4').name;
    // First the colour, since working it out is what finds the cover.
    b.addLineFlowCode(`${mine} = ${this.colour.build(builder, 'vec4') as string}`, this);
    b.addLineFlowCode(`output.${b.getBuiltin('sample_mask', 'sampleMask', 'u32', 'output')} = cover`, this);
    return mine;
  }
}
