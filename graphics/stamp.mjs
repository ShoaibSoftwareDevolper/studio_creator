import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const files = [
  'package.json',
  'package-lock.json',
  'tsconfig.json',
  '../schemas/render-display.schema.json',
  'stamp.mjs',
];
for (const d of ['src', 'dist']) {
  for (const name of readdirSync(d, { recursive: true })) {
    if ((d === 'src' ? /\.tsx?$/ : /\.js$/).test(name)) files.push(d + '/' + name);
  }
}
const hashes = Object.fromEntries(
  files.sort().map((f) => [f, createHash('sha256').update(readFileSync(f)).digest('hex')]),
);
writeFileSync('dist/build.json', JSON.stringify(hashes));
