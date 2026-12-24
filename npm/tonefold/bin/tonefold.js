#!/usr/bin/env node
const { spawnSync } = require('child_process');
const name = `@tonefold/cli-${process.platform}-${process.arch}`;
let bin;
try {
  bin = require.resolve(`${name}/bin/tonefold${process.platform === 'win32' ? '.exe' : ''}`);
} catch {
  console.error(`tonefold: no prebuilt binary for ${process.platform}-${process.arch} (looked for ${name}).\nSupported: macOS (arm64, x64), Linux (x64, arm64, static), Windows (x64).\nIf you installed with --no-optional, reinstall without it.`);
  process.exit(1);
}
const r = spawnSync(bin, process.argv.slice(2), { stdio: 'inherit' });
if (r.error) {
  console.error(`tonefold: could not start ${bin}: ${r.error.message}`);
  process.exit(1);
}
process.exit(r.status ?? (r.signal ? 1 : 0));
