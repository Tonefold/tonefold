# Contributing

## Report a call it read wrong

Open an issue with:

1. the command you ran and its full output,
2. what you heard that it missed or got wrong, with the time in the call,
3. the version (`npm view tonefold version` or `pip show tonefold`).

Attach audio only if you made it yourself or everyone on it agreed. Never attach a customer's call.

## Send a change

```bash
cargo test --release
cargo test -p tonefold-wasm
cargo build --release --target wasm32-unknown-unknown -p tonefold-wasm
```

Keep a pull request to one thing, and show the output before and after. A change in behaviour comes with a test. Tests that need a real song skip when `samples/` is absent.

By contributing you agree that your work is licensed under Apache-2.0.
