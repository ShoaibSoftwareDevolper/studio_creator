import { readFileSync } from 'node:fs';
import { Ajv2020 } from 'ajv/dist/2020.js';
import { uniqueKeys } from './editorial.js';

type Size = { width: number; height: number };
export type Plane = {
  sequence?: unknown; finish?: unknown; coverage?: unknown; blend?: string;
  id: string;
  kind: 'image' | 'group' | 'rectangle' | 'ellipse' | 'text';
  parent: number;
  size: [number, number];
  file: string | null;
  fill: string | null;
  matte: string | null;
  text: null | {
    typeset?: unknown;
    box: [number, number];
    weight: number;
    size: number;
    tracking: number;
    line_height: number;
    align: 'start' | 'center' | 'end';
    fill: string;
    content: string;
  };
};
export type Sample = {
  matrix: number[];
  mask_matrix?: unknown;
  opacity: number;
  local_frame: string;
  clip: [number, number, number, number] | null;
};
export type Display = {
  version: 1 | 2;
  shutter?: unknown;
  exposures?: unknown;
  revision: string;
  scene: string;
  canvas: Size;
  resolution: Size;
  fps: { num: string; den: string };
  span: { start: string; end: string };
  mode: 'still' | 'movie' | 'overlay';
  backend: string;
  linear: boolean;
  profile: string;
  planes: Plane[];
  frames: (Sample | null)[][];
};
const ajv = new Ajv2020({ strict: false });
const validate = ajv.compile(
  JSON.parse(
    readFileSync(new URL('../../schemas/render-display.schema.json', import.meta.url), 'utf8'),
  ),
);
export function parseDisplay(json: string, request: Record<string, unknown>): Display {
  if (Buffer.byteLength(json) > 4194304) throw Error('Budget');
  uniqueKeys(json);
  const p = JSON.parse(json) as Display;
  if (!validate(p)) throw Error('Invalid display schema');
  const span = request.frame_range as Display['span'],
    fps = request.frame_rate as Display['fps'],
    size = request.resolution as Size;
  if (
    p.backend !== 'remotion' ||
    p.linear ||
    p.revision !== request.revision_hash ||
    p.scene !== request.scene_id ||
    p.profile !== request.profile ||
    request.backend !== p.backend ||
    span.start !== p.span.start ||
    span.end !== p.span.end ||
    BigInt(span.end) - BigInt(span.start) !== BigInt(p.frames.length) ||
    fps.num !== p.fps.num ||
    fps.den !== p.fps.den ||
    size.width !== p.resolution.width ||
    size.height !== p.resolution.height
  )
    throw Error('Display request mismatch');
  const opts = request.backend_options as {
    mode: string;
    motion_version?: number;
    samples?: number;
  };
  if (
    (opts.motion_version ?? 1) !== p.version ||
    p.shutter != null ||
    p.exposures != null ||
    opts.samples !== undefined
  )
    throw Error('Incompatible motion policy');
  const color = request.color as {
    linear_light_required: boolean;
    compositing_domain: string;
    working_transfer: string;
  };
  if (
    color.linear_light_required ||
    color.compositing_domain !== 'encoded' ||
    color.working_transfer !== 'srgb' ||
    opts.mode !== p.mode ||
    (p.mode === 'still' && p.frames.length !== 1)
  )
    throw Error('Incompatible render policy');
  const files = request.input_manifest as { content_sha256: string; media_type: string }[];
  p.planes.forEach((l, i) => {
    for (const f of [l.file, l.matte]) {
      if (
        f &&
        !files.some(
          (a) =>
            a.content_sha256 === f.slice(0, 64) &&
            a.media_type === (f.endsWith('.png') ? 'image/png' : 'font/ttf'),
        )
      )
        throw Error('Unbound file');
    }
    if (
      l.sequence != null || l.finish != null || l.coverage != null || (l.blend ?? 'normal') !== 'normal' ||
      l.parent >= i ||
      (l.parent >= 0 && p.planes[l.parent]?.kind !== 'group') ||
      (l.kind === 'text' && (!l.text || l.text.typeset != null || !l.file?.endsWith('.ttf'))) ||
      (l.kind === 'image' && !l.file?.endsWith('.png')) ||
      ((l.kind === 'ellipse' || l.kind === 'rectangle') && !/^#[a-f0-9]{6}$/i.test(l.fill ?? ''))
    )
      throw Error('Invalid layer');
  });
  for (const row of p.frames)
    if (
      row.length !== p.planes.length ||
      row.some(
        (s, i) =>
          s &&
          (s.mask_matrix != null || !s.matrix.every(Number.isSafeInteger) ||
            (p.planes[i]!.parent >= 0 && !row[p.planes[i]!.parent])),
      )
    )
      throw Error('Invalid samples');
  return p;
}
