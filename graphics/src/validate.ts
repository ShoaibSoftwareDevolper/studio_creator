import { editorialNames } from './editorial.js';
/** Test/interop entry point; deliberately not a renderer. */
import { readBoundedUtf8 } from './bounded-input.js';
import { parseContract, exactFrameTime, type ContractName } from './contracts.js';
try {
  const name = process.argv[2];
  if (![...editorialNames, 'renderer-request', 'renderer-result', 'media-record'].includes(name ?? '')) throw new Error('Unsupported contract');
  const text = readBoundedUtf8(0, 1_048_576);
  const payload = parseContract(name as ContractName, text);
  const response: Record<string, unknown> = { valid: true, payload };
  if (name === 'renderer-request') {
    const range = payload.frame_range as { start: string; end: string };
    response.start_time = exactFrameTime(range.start, payload.frame_rate as { num: string; den: string });
  }
  process.stdout.write(JSON.stringify(response) + '\n');
} catch {
  process.stderr.write('Contract validation failed\n');
  process.exitCode = 2;
}
