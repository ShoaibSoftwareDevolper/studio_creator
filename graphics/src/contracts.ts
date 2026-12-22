import { editorialNames, relations, uniqueKeys } from './editorial.js';
/** Runtime schema binding. Python models generate all field definitions. */
import { readFileSync } from 'node:fs';
import { Ajv2020 } from 'ajv/dist/2020.js';
import type { ValidateFunction } from 'ajv';
type ObjectValue = Record<string, unknown>;
export type ContractName = typeof editorialNames[number] | 'renderer-request' | 'renderer-result' | 'media-record';
const object = (x: unknown): x is ObjectValue => x !== null && typeof x === 'object' && !Array.isArray(x);
// Derive the common digit bound from Python's generated schema, not a parallel constant.
const requestSchema = JSON.parse(readFileSync(new URL('../../schemas/renderer-request.schema.json', import.meta.url), 'utf8'));
const maxIntegerDigits: number = requestSchema.$defs.FrameRange.properties.start.maxLength;
if (!Number.isSafeInteger(maxIntegerDigits) || maxIntegerDigits <= 0) throw new Error('Missing integer boundary schema');
const integer = (x: unknown): x is string => typeof x === 'string'
  && (x.startsWith('-') ? x.length - 1 : x.length) <= maxIntegerDigits
  && /^(0|-[1-9][0-9]*|[1-9][0-9]*)$/.test(x);
const rational = (x: unknown): x is { num: string; den: string } => object(x) && integer(x.num) && integer(x.den) && BigInt(x.den) > 0n;
const range = (x: unknown): x is { start: string; end: string } => object(x) && integer(x.start) && integer(x.end);
function gcd(a: bigint, b: bigint): bigint {
  a = a < 0n ? -a : a;
  while (b !== 0n) [a, b] = [b, a % b];
  return a;
}
const ajv = new Ajv2020({ strict: true, allErrors: true, coerceTypes: false, useDefaults: false, removeAdditional: false });
ajv.addKeyword({ keyword: "discriminator", schemaType: "object" });
function assertion(name: string, type: 'object' | 'string', check: (data: unknown) => boolean): void {
  ajv.addKeyword({ keyword: name, schemaType: 'boolean', type, errors: false,
    validate: (enabled: boolean, data: unknown) => {
      try { return !enabled || check(data); } catch { return false; }
    },
  });
}
assertion('x-reduced-rational', 'object', x => rational(x) && gcd(BigInt(x.num), BigInt(x.den)) === 1n);
assertion('x-ordered-range', 'object', x => range(x) && BigInt(x.start) <= BigInt(x.end));
assertion('x-ordered-time-range', 'object', x => object(x) && rational(x.start) && rational(x.end)
  && BigInt(x.start.num) * BigInt(x.end.den) <= BigInt(x.end.num) * BigInt(x.start.den));
assertion('x-relative-path', 'string', x => typeof x === 'string' && x.length > 0
  && !/[\\:\x00-\x1f]/.test(x) && !x.split('/').some(p => ['', '.', '..'].includes(p)));
assertion('x-render-color', 'object', x => {
  if (!object(x) || !object(x.output)) return false;
  const output = x.output;
  return ['primaries', 'transfer', 'matrix', 'range', 'pixel_format', 'alpha'].every(k => output[k] !== null && output[k] !== undefined)
    && (x.linear_light_required !== true || (x.compositing_domain === 'linear' && x.working_transfer === 'linear'));
});
assertion('x-render-request', 'object', x => {
  if (!object(x) || !range(x.frame_range) || BigInt(x.frame_range.end) <= BigInt(x.frame_range.start) || !Array.isArray(x.input_manifest)) return false;
  const paths = x.input_manifest.map(a => object(a) ? a.path : undefined);
  return new Set(paths).size === paths.length && !paths.includes(x.output_destination);
});
assertion('x-render-result', 'object', x => {
  if (!object(x)) return false;
  const errors = x.errors ?? [];
  if (!Array.isArray(errors)) return false;
  return x.status === 'succeeded'
    ? Array.isArray(x.artifacts) && x.artifacts.length > 0 && integer(x.actual_frame_count)
      && BigInt(x.actual_frame_count) > 0n && object(x.actual_resolution)
      && errors.length === 0 && object(x.validation) && x.validation.status === 'passed'
    : errors.length > 0;
});
const validators = new Map<ContractName, ValidateFunction>();
function validator(name: ContractName): ValidateFunction {
  let value = validators.get(name);
  if (!value) {
    const schema = name === 'renderer-request' ? requestSchema : JSON.parse(readFileSync(new URL(`../../schemas/${name}.schema.json`, import.meta.url), 'utf8'));
    value = ajv.compile(schema);
    validators.set(name, value);
  }
  return value;
}
export function validateContract(name: ContractName, payload: unknown): ObjectValue {
  const check = validator(name);
  if (!check(payload)) {
    throw new Error(`Invalid ${name}: ${(check.errors ?? []).map(e => `${e.instancePath || '/'}:${e.keyword}`).join(', ')}`);
  }
  relations(name,payload as ObjectValue);
  return payload as ObjectValue;
}
export function parseContract(name: ContractName, json: string): ObjectValue {
  if (Buffer.byteLength(json)>1_048_576) throw new Error('Contract exceeds byte budget');
  const value=JSON.parse(json);
  if (editorialNames.some(x=>x===name)) uniqueKeys(json);
  return validateContract(name,value);
}
export function exactFrameTime(frame: string, fps: { num: string; den: string }): { num: string; den: string } {
  if (!integer(frame) || BigInt(frame) < 0n || !rational(fps) || BigInt(fps.num) <= 0n) throw new Error('Invalid exact frame boundary');
  const num = BigInt(frame) * BigInt(fps.den);
  const den = BigInt(fps.num);
  const factor = gcd(num, den);
  return { num: (num / factor).toString(), den: (den / factor).toString() };
}
