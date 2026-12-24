#!/bin/zsh
set -e
cd "$(dirname "$0")"
ENGINE=../..
OUT=${1:-dist}
rm -rf $OUT data; mkdir -p $OUT
put() { rm -rf data; mkdir -p data/scripts; cp "$ENGINE/target/$1/release/tonefold$2" "data/scripts/tonefold$2"; }
for t in aarch64-apple-darwin x86_64-apple-darwin; do
  put $t ""
  RUSTFLAGS="-C link-arg=-Wl,-platform_version,macos,11.0,15.0" MACOSX_DEPLOYMENT_TARGET=11.0 maturin build --release --target $t -o $OUT
done
for t in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
  put ${t/gnu/musl} ""
  maturin build --release --target $t --zig --compatibility manylinux2014 -o $OUT
done
put x86_64-pc-windows-gnu ".exe"
maturin build --release --target x86_64-pc-windows-gnu --zig -o $OUT
rm -rf data
ls -la $OUT
