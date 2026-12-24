import { mkdirSync, copyFileSync, writeFileSync, chmodSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, '..', 'target');
const version = '0.2.0';
const platforms = [
  ['darwin-arm64', 'aarch64-apple-darwin', 'darwin', 'arm64', ''],
  ['darwin-x64', 'x86_64-apple-darwin', 'darwin', 'x64', ''],
  ['linux-x64', 'x86_64-unknown-linux-musl', 'linux', 'x64', ''],
  ['linux-arm64', 'aarch64-unknown-linux-musl', 'linux', 'arm64', ''],
  ['win32-x64', 'x86_64-pc-windows-gnu', 'win32', 'x64', '.exe'],
];
for (const [id, triple, os, cpu, ext] of platforms) {
  const src = join(target, triple, 'release', `tonefold${ext}`);
  if (!existsSync(src)) throw new Error(`missing ${src}`);
  const out = join(here, 'dist', id);
  mkdirSync(join(out, 'bin'), { recursive: true });
  copyFileSync(src, join(out, 'bin', `tonefold${ext}`));
  if (!ext) chmodSync(join(out, 'bin', 'tonefold'), 0o755);
  writeFileSync(
    join(out, 'package.json'),
    JSON.stringify(
      { name: `@tonefold/cli-${id}`, version, description: `Tonefold native binary for ${os} ${cpu}. Install \`tonefold\` instead.`, license: 'Apache-2.0', repository: { type: 'git', url: 'git+https://github.com/Tonefold/tonefold.git' }, os: [os], cpu: [cpu], files: ['bin'], publishConfig: { access: 'public' } },
      null, 2,
    ) + '\n',
  );
  writeFileSync(join(out, 'README.md'), `Native binary for \`tonefold\` on ${os} ${cpu}. Do not install directly: \`npx -y tonefold\`.\n`);
}
console.log('built', platforms.length, 'platform packages in', join(here, 'dist'));
