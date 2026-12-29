// The browser engine built from this commit must be the version we publish: exits 1 when they differ.
import { readFileSync } from 'node:fs';
import { Tonefold } from '../crates/tonefold-wasm/js/tonefold.mjs';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');
const tf = await Tonefold.load(readFileSync(new URL('../target/wasm32-unknown-unknown/release/tonefold_wasm.wasm', import.meta.url)));
const found = {
  wasm: tf.version(),
  npm: JSON.parse(read('../npm/tonefold/package.json')).version,
  pypi: read('../crates/tonefold-py/pyproject.toml').match(/^version = "(.+)"/m)?.[1],
};
console.log(found);
if (new Set(Object.values(found)).size !== 1) {
  console.error('versions differ');
  process.exit(1);
}
