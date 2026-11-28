import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const wasmBytes = readFileSync(fileURLToPath(new URL('./d.wasm', import.meta.url)));
let mem;
let u8;
let chunks = [];
const syncView = () => {
  if (!u8 || u8.buffer !== mem.buffer) u8 = new Uint8Array(mem.buffer);
};

const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
  env: {
    io_read() { return 0; },
    io_write(ptr, len) {
      syncView();
      chunks.push(Buffer.from(u8.subarray(ptr >>> 0, (ptr >>> 0) + (len >>> 0))));
    },
  },
});
mem = inst.exports.memory;
const { alloc_raw, diff_raw } = inst.exports;

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldBuf = Buffer.from(input.old, 'utf8');
  const newBuf = Buffer.from(input.new, 'utf8');
  const newOff = (oldBuf.length + 64) & ~15;
  const base = alloc_raw(newOff + newBuf.length) >>> 0;
  syncView();
  u8.set(oldBuf, base);
  u8.set(newBuf, base + newOff);
  chunks = [];
  diff_raw(oldBuf.length >>> 0, newOff >>> 0, newBuf.length >>> 0);
  if (chunks.length === 0) return '';
  if (chunks.length === 1) return chunks[0].toString('utf8');
  return Buffer.concat(chunks).toString('utf8');
}
