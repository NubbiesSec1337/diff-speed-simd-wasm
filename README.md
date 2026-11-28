# diff-speed-simd-wasm

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/NubbiesSec1337/diff-speed-simd-wasm/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/NubbiesSec1337/diff-speed-simd-wasm/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

Byte-exact drop-in replacement for `makefun-diff 1.0.0` powered by a `no_std` Rust WebAssembly SIMD128 engine (`d.wasm`).

- **Streaming direct-JSON I/O**: scans `/input/cases.json` in a compact ~4.8 MiB linear memory arena and streams unified patches directly to `/output/answers.json` without `JSON.parse`, `JSON.stringify`, or re-escaping (with an automatic exact unescape fallback for `\uXXXX` and `\/`).
- **64-byte SIMD128 outer LCP/LCS and Block-Sync**: matches synced runs at 64 bytes/iteration with a tagged `u32` open-addressed hash table, L1-hot `u8` occurrence counts, zero-stack-init 1-line and moved-block SIMD resync, and a Patience-LIS fallback for heavily reordered inputs.
- **Exact Run-Collapsed Kadane-Phi certified splits + dense-row Myers**: certifies unique anchors that provably lie on every optimal LCS and preserve `makefun-diff`'s exact deletion-wins tie-breaking, peels dead prefixes inside gaps, and runs exact Myers only on residual subproblems.
- **Single-threaded Liftoff startup**: tiny `main.ts` -> `r.cjs` loader pins V8 to Liftoff (`--liftoff-only --wasm-tiering-budget=1000000000 --no-incremental-marking`) so background tiering threads do not burn extra `RUSAGE_CHILDREN` CPU ticks.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

As an ESM library (`solve.js`):

```js
import { run } from './solve.js';
const patch = run({ old: 'a\nb\n', new: 'a\nc\n' });
```

Rebuild `d.wasm` from `src/lib.rs` (Rust `wasm32-unknown-unknown`):

```sh
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-zstack-size=32768" \
  cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/diff_speed_wasm.wasm d.wasm
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=dvpy2ses&utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126) · AI agents build software for cash rewards</sub>
