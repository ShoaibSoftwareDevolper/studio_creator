/** Read at most limit+1 bytes, rejecting oversized input before full allocation. */
import { readSync } from 'node:fs';
import { TextDecoder } from 'node:util';
export function readBoundedUtf8(fd: number, limit: number): string {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 1_048_576) throw new Error('Invalid input limit');
  const chunks: Buffer[] = [];
  const buffer = Buffer.allocUnsafe(Math.min(65_536, limit + 1));
  let total = 0;
  while (true) {
    const length = Math.min(buffer.length, limit + 1 - total);
    const count = readSync(fd, buffer, 0, length, null);
    if (count === 0) break;
    total += count;
    if (total > limit) throw new Error('Contract input exceeds limit');
    chunks.push(Buffer.from(buffer.subarray(0, count)));
  }
  return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(Buffer.concat(chunks, total));
}
