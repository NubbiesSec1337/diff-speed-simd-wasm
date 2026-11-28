'use strict';
require('node:v8').setFlagsFromString('--liftoff-only --wasm-tiering-budget=1000000000 --no-incremental-marking --single-threaded-gc --no-concurrent-recompilation --no-concurrent-sparkplug --no-wasm-tier-up');
const fs = require('node:fs');
const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inFd = fs.openSync(inDir + '/cases.json', 'r');
const outFd = fs.openSync(outDir + '/answers.json', 'w', 0o644);
let mem, u8;
const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/d.wasm')), {
  env: {
    io_read(p, m) {
      if (u8.buffer !== mem.buffer) u8 = new Uint8Array(mem.buffer);
      return fs.readSync(inFd, u8, p >>> 0, m >>> 0, null);
    },
    io_write(p, l) {
      if (u8.buffer !== mem.buffer) u8 = new Uint8Array(mem.buffer);
      let o = p >>> 0, r = l >>> 0;
      while (r > 0) {
        const w = fs.writeSync(outFd, u8, o, r);
        o += w;
        r -= w;
      }
    },
  },
});
mem = inst.exports.memory;
u8 = new Uint8Array(mem.buffer);
inst.exports.run_stream();
fs.closeSync(inFd);
fs.closeSync(outFd);
