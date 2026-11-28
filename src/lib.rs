#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::arch::wasm32::*;
use core::mem::MaybeUninit;
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unreachable()
}

extern "C" {
    static __heap_base: u8;
    fn io_read(ptr: u32, max_len: u32) -> i32;
    fn io_write(ptr: u32, len: u32);
}

// ============================================================================
// 3.50 MiB Zero-Cold-Page Triple-Duty Overlaid Arena (56 WASM pages, 0 grows)
//
// Overlay layout inside the 512 KiB 8B-Interleaved L2-HT block (`ht_ptr`):
//   Stage 1 (Block-Sync):  [0 .. 512 KiB) = 65536 x u64 ((meta4<<32)|tag16|id16)
//   Stage 2 (Kadane+Myers):
//     [0 .. 480 KiB)       = Myers trace (122880 x i32, covers d <= 494 zero-spill)
//     [480 .. 512 KiB)     = CertSeg[4096] (8 bytes each)
//     runs_ptr (40 KiB)    = overlaid with Change[2560] after Kadane finishes!
//   Stage 3 (Emit):
//     [0 .. 512 KiB)       = Output buffer (flushes at 504 KiB -> 1 write/case!)
// ============================================================================
const HT_SLOTS: usize = 65536;
const HT_MASK: usize = HT_SLOTS - 1;
const HT_BYTES: usize = HT_SLOTS * 8; // 512 KiB (8B interleaved!)
const HT_MAX_IDS: u32 = 48000;

const OVERLAY_MYERS_CAP: usize = (480 * 1024) / 4; // 122880 i32s
const OVERLAY_SEGS_OFF: usize = 480 * 1024;
const OVERLAY_SEGS_CAP: usize = (32 * 1024) / 8; // 4096 CertSegs
const OUT_CAP: usize = 512 * 1024;
const OUT_FLUSH_AT: usize = 504 * 1024;

const INIT_IN_CAP: usize = 2624 * 1024; // 2.56 MiB (fits all 4 practice cases with 0 grows)
const FILL_TARGET: usize = 2592 * 1024;
const INIT_ID_CAP: usize = 36864; // 144 KiB meta4 + 36 KiB cnts
const INIT_LINE_CAP: usize = 40960; // 80 KiB ida + 80 KiB idb (u16)
const INIT_RUN_CAP: usize = 2560; // 40 KiB MatchRun (16B) / overlaid with 2560 Changes (16B)!

const MAX_FAST_OFF: usize = (1 << 22) - 1; // 4 MiB - 1
const MAX_FAST_LEN: usize = 1023;
const MAX_FAST_LINES: usize = 65530;

// 2-digit ASCII LUT for fast u32 formatting
static DIGITS2: [u8; 200] = *b"00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";

#[repr(C)]
#[derive(Copy, Clone)]
struct MatchRun {
    a_start: u16,
    b_start: u16,
    len: u16,
    w: u16,
    u_a: u16,
    u_b: u16,
    la: u16,
    lb: u16,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CertSeg {
    a_start: u16,
    b_start: u16,
    len: u16,
    after_m: u16,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Change {
    o: u32,
    p: u32,
    dels: u32,
    ins: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct LineSlice {
    off: u32,
    len: u32,
    no_nl: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct IdEntry32 {
    off: u32,
    len_nl: u32,
}

struct State {
    heap_end: usize,
    // Fixed/overlaid 256 KiB block
    ht_ptr: usize,
    out_ptr: usize,
    out_pos: usize,
    // Streaming input buffer
    in_ptr: usize,
    in_cap: usize,
    in_pos: usize,
    in_end: usize,
    in_eof: bool,
    txt_base: usize,
    // Compact fast-path tables
    meta_ptr: usize, // u32: (off << 10) | len
    cnt_ptr: usize,  // u8: (cb << 2) | ca
    id_cap: usize,
    num_ids: u32,
    ida_ptr: usize, // u16
    ida_cap: usize,
    idb_ptr: usize, // u16
    idb_cap: usize,
    runs_ptr: usize, // MatchRun (16B)
    runs_cap: usize,
    // Dynamic pointers (reset to overlay each case, grow onto heap only if needed)
    segs_ptr: usize,
    segs_cap: usize,
    chg_ptr: usize,
    chg_cap: usize,
    chg_len: usize,
    myers_ptr: usize,
    myers_cap: usize,
    // Context slices for outer LCP/LCS
    ctx_pre: [LineSlice; 3],
    ctx_pre_len: usize,
    ctx_suf: [LineSlice; 3],
    ctx_suf_len: usize,
    old_bare: bool,
    new_bare: bool,
}

static mut S: State = State {
    heap_end: 0,
    ht_ptr: 0,
    out_ptr: 0,
    out_pos: 0,
    in_ptr: 0,
    in_cap: 0,
    in_pos: 0,
    in_end: 0,
    in_eof: false,
    txt_base: 0,
    meta_ptr: 0,
    cnt_ptr: 0,
    id_cap: 0,
    num_ids: 0,
    ida_ptr: 0,
    ida_cap: 0,
    idb_ptr: 0,
    idb_cap: 0,
    runs_ptr: 0,
    runs_cap: 0,
    segs_ptr: 0,
    segs_cap: 0,
    chg_ptr: 0,
    chg_cap: 0,
    chg_len: 0,
    myers_ptr: 0,
    myers_cap: 0,
    ctx_pre: [LineSlice { off: 0, len: 0, no_nl: 0 }; 3],
    ctx_pre_len: 0,
    ctx_suf: [LineSlice { off: 0, len: 0, no_nl: 0 }; 3],
    ctx_suf_len: 0,
    old_bare: false,
    new_bare: false,
};

#[inline(always)]
unsafe fn ensure_mem(needed_end: usize) {
    let cur_bytes = memory_size(0) << 16;
    if needed_end > cur_bytes {
        let extra = ((needed_end - cur_bytes) + 65535) >> 16;
        if memory_grow(0, extra) == usize::MAX {
            unreachable();
        }
    }
}

#[inline(never)]
unsafe fn bump_alloc(bytes: usize, align: usize) -> usize {
    let p = (S.heap_end + (align - 1)) & !(align - 1);
    let end = p + bytes;
    ensure_mem(end);
    S.heap_end = end;
    p
}

#[inline(never)]
unsafe fn init_arena() {
    if S.ht_ptr != 0 {
        return;
    }
    let hb = (&__heap_base as *const u8) as usize;
    S.heap_end = (hb + 63) & !63;
    S.ht_ptr = bump_alloc(HT_BYTES, 64);
    S.out_ptr = S.ht_ptr;
    S.cnt_ptr = bump_alloc(INIT_ID_CAP + 16, 64);
    S.meta_ptr = bump_alloc((INIT_ID_CAP + 2) * 4, 16);
    S.id_cap = INIT_ID_CAP;
    S.ida_ptr = bump_alloc(INIT_LINE_CAP * 2, 16);
    S.ida_cap = INIT_LINE_CAP;
    S.idb_ptr = bump_alloc(INIT_LINE_CAP * 2, 16);
    S.idb_cap = INIT_LINE_CAP;
    S.runs_ptr = bump_alloc(INIT_RUN_CAP * 16, 16);
    S.runs_cap = INIT_RUN_CAP;
    S.in_ptr = bump_alloc(INIT_IN_CAP + 256, 64);
    S.in_cap = INIT_IN_CAP;
    reset_overlay();
}

#[inline(always)]
unsafe fn reset_overlay() {
    S.myers_ptr = S.ht_ptr;
    S.myers_cap = OVERLAY_MYERS_CAP;
    S.segs_ptr = S.ht_ptr + OVERLAY_SEGS_OFF;
    S.segs_cap = OVERLAY_SEGS_CAP;
    S.chg_ptr = S.runs_ptr;
    S.chg_cap = S.runs_cap;
    S.out_ptr = S.ht_ptr;
}

// ============================================================================
// Output helpers
// ============================================================================
#[inline(never)]
unsafe fn out_flush() {
    if S.out_pos > 0 {
        io_write(S.out_ptr as u32, S.out_pos as u32);
        S.out_pos = 0;
    }
}

#[cold]
#[inline(never)]
unsafe fn out_bytes_long(src: *const u8, len: usize) {
    let mut off = 0usize;
    while off < len {
        if S.out_pos >= OUT_FLUSH_AT {
            out_flush();
        }
        let avail = OUT_CAP - S.out_pos;
        let chunk = (len - off).min(avail);
        core::ptr::copy_nonoverlapping(src.add(off), (S.out_ptr + S.out_pos) as *mut u8, chunk);
        S.out_pos += chunk;
        off += chunk;
    }
}

#[inline(always)]
unsafe fn out_byte_slow(b: u8) {
    if S.out_pos >= OUT_FLUSH_AT {
        out_flush();
    }
    *((S.out_ptr + S.out_pos) as *mut u8) = b;
    S.out_pos += 1;
}

#[inline(never)]
unsafe fn write_u32_fast(out_base: *mut u8, opos: &mut usize, v: u32) {
    let dst = out_base.add(*opos);
    if v < 10 {
        *dst = b'0' + v as u8;
        *opos += 1;
        return;
    }
    if v < 100 {
        let d = (v as usize) * 2;
        core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(d), dst, 2);
        *opos += 2;
        return;
    }
    if v < 10000 {
        let hi = (v / 100) as usize;
        let lo = (v % 100) as usize;
        if hi < 10 {
            *dst = b'0' + hi as u8;
            core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(lo * 2), dst.add(1), 2);
            *opos += 3;
        } else {
            core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(hi * 2), dst, 2);
            core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(lo * 2), dst.add(2), 2);
            *opos += 4;
        }
        return;
    }
    if v < 100000 {
        let d0 = v / 10000;
        let rem = v - d0 * 10000;
        let hi = (rem / 100) as usize;
        let lo = (rem % 100) as usize;
        *dst = b'0' + d0 as u8;
        core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(hi * 2), dst.add(1), 2);
        core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(lo * 2), dst.add(3), 2);
        *opos += 5;
        return;
    }
    write_u32_slow(out_base, opos, v);
}

#[cold]
#[inline(never)]
unsafe fn write_u32_slow(out_base: *mut u8, opos: &mut usize, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10usize;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    let len = 10 - i;
    core::ptr::copy_nonoverlapping(buf.as_ptr().add(i), out_base.add(*opos), len);
    *opos += len;
}

// ============================================================================
// Streaming input buffer helpers
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn in_grow() {
    let new_cap = S.in_cap * 2;
    let new_ptr = bump_alloc(new_cap + 256, 64);
    if S.in_end > 0 {
        core::ptr::copy_nonoverlapping(S.in_ptr as *const u8, new_ptr as *mut u8, S.in_end);
    }
    S.in_ptr = new_ptr;
    S.in_cap = new_cap;
}

#[inline(never)]
unsafe fn in_slide_and_fill(target_min: usize) {
    if S.in_pos > 0 {
        let rem = S.in_end - S.in_pos;
        if rem > 0 {
            core::ptr::copy((S.in_ptr + S.in_pos) as *const u8, S.in_ptr as *mut u8, rem);
        }
        S.in_end = rem;
        S.in_pos = 0;
    }
    while !S.in_eof && S.in_end < target_min {
        if S.in_end >= S.in_cap {
            in_grow();
        }
        let want = (target_min - S.in_end).min(S.in_cap - S.in_end);
        let got = io_read((S.in_ptr + S.in_end) as u32, want as u32);
        if got <= 0 {
            S.in_eof = true;
            break;
        }
        S.in_end += got as usize;
    }
    core::ptr::write_bytes((S.in_ptr + S.in_end) as *mut u8, 0, 64);
}

#[cold]
#[inline(never)]
unsafe fn in_ensure_more(chunk: usize) -> bool {
    if S.in_eof {
        return false;
    }
    if S.in_end + chunk > S.in_cap {
        in_grow();
    }
    let got = io_read((S.in_ptr + S.in_end) as u32, chunk as u32);
    if got <= 0 {
        S.in_eof = true;
        return false;
    }
    S.in_end += got as usize;
    core::ptr::write_bytes((S.in_ptr + S.in_end) as *mut u8, 0, 64);
    true
}

#[inline(never)]
unsafe fn skip_ws() {
    let mut p = S.in_pos;
    let base = S.in_ptr as *const u8;
    loop {
        let end = S.in_end;
        while p < end {
            if *base.add(p) > b' ' {
                S.in_pos = p;
                return;
            }
            p += 1;
        }
        S.in_pos = p;
        if !in_ensure_more(256 * 1024) {
            return;
        }
    }
}

#[inline(always)]
unsafe fn peek_byte() -> u8 {
    if S.in_pos >= S.in_end {
        if !in_ensure_more(256 * 1024) || S.in_pos >= S.in_end {
            return 0;
        }
    }
    *((S.in_ptr + S.in_pos) as *const u8)
}

#[inline(never)]
unsafe fn scan_json_string_end(start: usize) -> usize {
    let mut p = start;
    let q_splat = i8x16_splat(b'"' as i8);
    loop {
        let base = S.in_ptr as *const u8;
        let end = S.in_end;
        while p + 64 <= end {
            let eq0 = i8x16_eq(v128_load(base.add(p) as *const v128), q_splat);
            let eq1 = i8x16_eq(v128_load(base.add(p + 16) as *const v128), q_splat);
            let eq2 = i8x16_eq(v128_load(base.add(p + 32) as *const v128), q_splat);
            let eq3 = i8x16_eq(v128_load(base.add(p + 48) as *const v128), q_splat);
            if !v128_any_true(v128_or(v128_or(eq0, eq1), v128_or(eq2, eq3))) {
                p += 64;
                continue;
            }
            let mut mask = (i8x16_bitmask(eq0) as u64)
                | ((i8x16_bitmask(eq1) as u64) << 16)
                | ((i8x16_bitmask(eq2) as u64) << 32)
                | ((i8x16_bitmask(eq3) as u64) << 48);
            while mask != 0 {
                let qp = p + (mask.trailing_zeros() as usize);
                if qp == start || *base.add(qp - 1) != b'\\' {
                    return qp;
                }
                let mut bs = 0usize;
                let mut k = qp;
                while k > start && *base.add(k - 1) == b'\\' {
                    bs += 1;
                    k -= 1;
                }
                if (bs & 1) == 0 {
                    return qp;
                }
                mask &= mask - 1;
            }
            p += 64;
        }
        while p < end {
            if *base.add(p) == b'"' {
                let mut bs = 0usize;
                let mut k = p;
                while k > start && *base.add(k - 1) == b'\\' {
                    bs += 1;
                    k -= 1;
                }
                if (bs & 1) == 0 {
                    return p;
                }
            }
            p += 1;
        }
        if !in_ensure_more(256 * 1024) {
            return p;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn skip_json_value() {
    skip_ws();
    match peek_byte() {
        b'"' => {
            S.in_pos += 1;
            let e = scan_json_string_end(S.in_pos);
            S.in_pos = e + 1;
        }
        b'{' => {
            S.in_pos += 1;
            skip_ws();
            if peek_byte() == b'}' { S.in_pos += 1; return; }
            loop {
                skip_ws(); S.in_pos += 1;
                let ke = scan_json_string_end(S.in_pos);
                S.in_pos = ke + 1; skip_ws(); S.in_pos += 1;
                skip_json_value(); skip_ws();
                if peek_byte() == b',' { S.in_pos += 1; } else { S.in_pos += 1; return; }
            }
        }
        b'[' => {
            S.in_pos += 1;
            skip_ws();
            if peek_byte() == b']' { S.in_pos += 1; return; }
            loop {
                skip_json_value(); skip_ws();
                if peek_byte() == b',' { S.in_pos += 1; } else { S.in_pos += 1; return; }
            }
        }
        _ => {
            loop {
                while S.in_pos < S.in_end {
                    let c = *((S.in_ptr + S.in_pos) as *const u8);
                    if c == b',' || c == b'}' || c == b']' || c <= b' ' { return; }
                    S.in_pos += 1;
                }
                if !in_ensure_more(256 * 1024) { return; }
            }
        }
    }
}

// ============================================================================
// Single-Multiply O(1) Hash + Fast Equality + Compact meta4/u16 Interning
// ============================================================================
#[inline(always)]
unsafe fn hash_line(ptr: *const u8, len: usize) -> u32 {
    let h = if len >= 8 {
        let w0 = core::ptr::read_unaligned(ptr as *const u64);
        let w1 = core::ptr::read_unaligned(ptr.add(len - 8) as *const u64);
        let w2 = core::ptr::read_unaligned(ptr.add((len >> 1) - 4) as *const u64);
        ((w0 ^ w1.rotate_left(21) ^ w2.rotate_left(42)) ^ (len as u64))
            .wrapping_mul(0x9e3779b97f4a7c15)
    } else {
        let mask = (1u64 << (len << 3)) - 1;
        let w0 = core::ptr::read_unaligned(ptr as *const u64) & mask;
        (w0 ^ (len as u64)).wrapping_mul(0x9e3779b97f4a7c15)
    };
    (h ^ (h >> 32)) as u32
}

#[inline(never)]
unsafe fn bytes_eq(a: *const u8, b: *const u8, len: usize) -> bool {
    if len >= 16 {
        let mut i = 0usize;
        while i + 16 <= len {
            if v128_any_true(v128_xor(
                v128_load(a.add(i) as *const v128),
                v128_load(b.add(i) as *const v128),
            )) {
                return false;
            }
            i += 16;
        }
        if i < len
            && v128_any_true(v128_xor(
                v128_load(a.add(len - 16) as *const v128),
                v128_load(b.add(len - 16) as *const v128),
            ))
        {
            return false;
        }
        return true;
    }
    if len >= 8 {
        return core::ptr::read_unaligned(a as *const u64) == core::ptr::read_unaligned(b as *const u64)
            && core::ptr::read_unaligned(a.add(len - 8) as *const u64)
                == core::ptr::read_unaligned(b.add(len - 8) as *const u64);
    }
    let m = (1u64 << (len << 3)) - 1;
    ((core::ptr::read_unaligned(a as *const u64) ^ core::ptr::read_unaligned(b as *const u64)) & m) == 0
}

#[inline(never)]
unsafe fn eq_fast(a: *const u8, b: *const u8, len: usize) -> bool {
    if len <= 16 {
        if len >= 8 {
            return core::ptr::read_unaligned(a as *const u64) == core::ptr::read_unaligned(b as *const u64)
                && core::ptr::read_unaligned(a.add(len - 8) as *const u64)
                    == core::ptr::read_unaligned(b.add(len - 8) as *const u64);
        }
        let m = (1u64 << (len << 3)) - 1;
        return ((core::ptr::read_unaligned(a as *const u64) ^ core::ptr::read_unaligned(b as *const u64)) & m) == 0;
    }
    if len <= 32 {
        let x0 = v128_xor(v128_load(a as *const v128), v128_load(b as *const v128));
        let x1 = v128_xor(
            v128_load(a.add(len - 16) as *const v128),
            v128_load(b.add(len - 16) as *const v128),
        );
        return !v128_any_true(v128_or(x0, x1));
    }
    if len <= 64 {
        let x0 = v128_xor(v128_load(a as *const v128), v128_load(b as *const v128));
        let x1 = v128_xor(v128_load(a.add(16) as *const v128), v128_load(b.add(16) as *const v128));
        let x2 = v128_xor(v128_load(a.add(len - 32) as *const v128), v128_load(b.add(len - 32) as *const v128));
        let x3 = v128_xor(v128_load(a.add(len - 16) as *const v128), v128_load(b.add(len - 16) as *const v128));
        return !v128_any_true(v128_or(v128_or(x0, x1), v128_or(x2, x3)));
    }
    bytes_eq(a, b, len)
}

#[cold]
#[inline(never)]
unsafe fn grow_ids() {
    let new_cap = (S.id_cap * 2).min(65536);
    let new_meta = bump_alloc((new_cap + 2) * 4, 16);
    core::ptr::copy_nonoverlapping(S.meta_ptr as *const u32, new_meta as *mut u32, (S.num_ids as usize) + 1);
    let new_cnt = bump_alloc(new_cap + 16, 64);
    core::ptr::copy_nonoverlapping(S.cnt_ptr as *const u8, new_cnt as *mut u8, (S.num_ids as usize) + 1);
    S.meta_ptr = new_meta;
    S.cnt_ptr = new_cnt;
    S.id_cap = new_cap;
}

#[cold]
#[inline(never)]
unsafe fn grow_ida(len: usize) {
    let new_cap = (S.ida_cap * 2).min(65536);
    let new_ptr = bump_alloc(new_cap * 2, 16);
    core::ptr::copy_nonoverlapping(S.ida_ptr as *const u16, new_ptr as *mut u16, len);
    S.ida_ptr = new_ptr;
    S.ida_cap = new_cap;
}

#[cold]
#[inline(never)]
unsafe fn grow_idb(len: usize) {
    let new_cap = (S.idb_cap * 2).min(65536);
    let new_ptr = bump_alloc(new_cap * 2, 16);
    core::ptr::copy_nonoverlapping(S.idb_ptr as *const u16, new_ptr as *mut u16, len);
    S.idb_ptr = new_ptr;
    S.idb_cap = new_cap;
}

#[cold]
#[inline(never)]
unsafe fn grow_runs(len: usize) {
    let new_cap = S.runs_cap * 2;
    let new_ptr = bump_alloc(new_cap * 16, 16);
    core::ptr::copy_nonoverlapping(S.runs_ptr as *const MatchRun, new_ptr as *mut MatchRun, len);
    S.runs_ptr = new_ptr;
    S.runs_cap = new_cap;
}

#[inline(always)]
unsafe fn push_run(len: &mut usize, a_start: usize, b_start: usize, rlen: usize) {
    if rlen == 0 {
        return;
    }
    if *len >= S.runs_cap {
        grow_runs(*len);
    }
    *((S.runs_ptr as *mut MatchRun).add(*len)) = MatchRun {
        a_start: a_start as u16,
        b_start: b_start as u16,
        len: rlen as u16,
        w: 0,
        u_a: 0,
        u_b: 0,
        la: 0,
        lb: 0,
    };
    *len += 1;
}

#[inline(always)]
unsafe fn intern_synced_fast(
    base: *const u8,
    ht: *mut u64,
    meta: *mut u32,
    cnts: *mut u8,
    num_ids: &mut u32,
    off: u32,
    len: u32,
) -> u16 {
    let ptr = base.add(off as usize);
    let ulen = len as usize;
    let h = hash_line(ptr, ulen);
    let tag = h & 0xFFFF_0000;
    let mut slot = (h as usize) & HT_MASK;
    loop {
        let sv = *ht.add(slot);
        let lo = sv as u32;
        if lo == 0 {
            *num_ids += 1;
            let id = *num_ids;
            let m = (off << 10) | len;
            *meta.add(id as usize) = m;
            *cnts.add(id as usize) = 5;
            *ht.add(slot) = ((m as u64) << 32) | ((tag | id) as u64);
            return id as u16;
        }
        if (lo & 0xFFFF_0000) == tag {
            let m = (sv >> 32) as u32;
            if (m & 1023) == len && eq_fast(ptr, base.add((m >> 10) as usize), ulen) {
                let id = (lo & 0xFFFF) as usize;
                *cnts.add(id) = 10;
                return id as u16;
            }
        }
        slot = (slot + 1) & HT_MASK;
    }
}

#[inline(never)]
unsafe fn intern_side(off: usize, len: usize, mode: u8) -> Result<u16, ()> {
    if len > MAX_FAST_LEN || off > MAX_FAST_OFF || S.num_ids >= HT_MAX_IDS {
        return Err(());
    }
    if (S.num_ids as usize) + 2 >= S.id_cap {
        grow_ids();
    }
    let base = S.txt_base as *const u8;
    let ptr = base.add(off);
    let h = hash_line(ptr, len);
    let tag = h & 0xFFFF_0000;
    let ht = S.ht_ptr as *mut u64;
    let meta = S.meta_ptr as *mut u32;
    let cnts = S.cnt_ptr as *mut u8;
    let len32 = len as u32;
    let mut slot = (h as usize) & HT_MASK;
    loop {
        let sv = *ht.add(slot);
        let lo = sv as u32;
        if lo == 0 {
            S.num_ids += 1;
            let id = S.num_ids;
            let m = ((off as u32) << 10) | len32;
            *meta.add(id as usize) = m;
            *cnts.add(id as usize) = if mode == 3 { 5 } else if mode == 1 { 1 } else { 4 };
            *ht.add(slot) = ((m as u64) << 32) | ((tag | id) as u64);
            return Ok(id as u16);
        }
        if (lo & 0xFFFF_0000) == tag {
            let m = (sv >> 32) as u32;
            if (m & 1023) == len32 && eq_fast(ptr, base.add((m >> 10) as usize), len) {
                let id = (lo & 0xFFFF) as usize;
                let c = cnts.add(id);
                let cur = *c;
                let mut ca = cur & 3;
                let mut cb = (cur >> 2) & 3;
                if (mode & 1) != 0 && ca < 2 { ca += 1; }
                if (mode & 2) != 0 && cb < 2 { cb += 1; }
                *c = (cb << 2) | ca;
                return Ok(id as u16);
            }
        }
        slot = (slot + 1) & HT_MASK;
    }
}

#[inline(always)]
unsafe fn push_ida_checked(na: &mut usize, id: u16) -> Result<(), ()> {
    if *na >= MAX_FAST_LINES { return Err(()); }
    if *na >= S.ida_cap { grow_ida(*na); }
    *((S.ida_ptr as *mut u16).add(*na)) = id;
    *na += 1;
    Ok(())
}

#[inline(always)]
unsafe fn push_idb_checked(nb: &mut usize, id: u16) -> Result<(), ()> {
    if *nb >= MAX_FAST_LINES { return Err(()); }
    if *nb >= S.idb_cap { grow_idb(*nb); }
    *((S.idb_ptr as *mut u16).add(*nb)) = id;
    *nb += 1;
    Ok(())
}

// ============================================================================
// Escaped JSON line scanner + Outer LCP/LCS
// ============================================================================
#[inline(always)]
unsafe fn is_escaped_line_start(base: *const u8, start: usize, p: usize) -> bool {
    if p == start { return true; }
    if p < start + 2 || *base.add(p - 1) != b'n' || *base.add(p - 2) != b'\\' { return false; }
    if p == start + 2 || *base.add(p - 3) != b'\\' { return true; }
    let mut bs = 0usize;
    let mut k = p - 2;
    while k > start && *base.add(k - 1) == b'\\' { bs += 1; k -= 1; }
    (bs & 1) == 0
}

#[inline(never)]
unsafe fn next_line_end_fast(base: *const u8, p: usize, end: usize) -> Result<usize, ()> {
    let bs_splat = i8x16_splat(b'\\' as i8);
    let mut cur = p;
    while cur + 32 <= end {
        let v0 = v128_load(base.add(cur) as *const v128);
        let v1 = v128_load(base.add(cur + 16) as *const v128);
        let mut m = (i8x16_bitmask(i8x16_eq(v0, bs_splat)) as u32)
            | ((i8x16_bitmask(i8x16_eq(v1, bs_splat)) as u32) << 16);
        let mut step = 32usize;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            let pos = cur + tz;
            if pos + 1 < end {
                let nxt = *base.add(pos + 1);
                if nxt == b'n' { return Ok(pos + 2); }
                if nxt == b'r' {
                    if pos + 3 < end && *base.add(pos + 2) == b'\\' && *base.add(pos + 3) == b'n' {
                        return Ok(pos + 4);
                    }
                } else if nxt == b'u' || nxt == b'/' { return Err(()); }
                else if nxt == b'\\' {
                    if tz + 1 < 32 { m &= !(1u32 << (tz + 1)); } else { step = 33; break; }
                }
            }
            m &= m - 1;
        }
        cur += step;
    }
    while cur < end {
        if *base.add(cur) == b'\\' && cur + 1 < end {
            let nxt = *base.add(cur + 1);
            if nxt == b'n' { return Ok(cur + 2); }
            if nxt == b'u' || nxt == b'/' { return Err(()); }
            cur += 2;
        } else {
            cur += 1;
        }
    }
    Ok(end)
}

#[inline(never)]
unsafe fn sync_hit_8(base: *const u8, pa: usize, a_end: usize, pb: usize, b_end: usize) -> bool {
    if pa + 16 <= a_end && pb + 16 <= b_end {
        return !v128_any_true(v128_xor(
            v128_load(base.add(pa) as *const v128),
            v128_load(base.add(pb) as *const v128),
        ));
    }
    let ra = a_end - pa;
    let rb = b_end - pb;
    ra == rb && ra > 0 && bytes_eq(base.add(pa), base.add(pb), ra)
}

#[inline(never)]
unsafe fn trim_outer_lcp_lcs_escaped(
    a_off: usize,
    a_end: usize,
    b_off: usize,
    b_end: usize,
) -> Result<(u32, u32, usize, usize, usize, usize), ()> {
    let base = S.txt_base as *const u8;
    let bs_splat = i8x16_splat(b'\\' as i8);

    // Detect bare endings in O(1)
    S.old_bare = a_end > a_off && !is_escaped_line_start(base, a_off, a_end);
    S.new_bare = b_end > b_off && !is_escaped_line_start(base, b_off, b_end);

    let mut pa = a_off;
    let mut pb = b_off;
    let mut line_start_a = a_off;
    let mut lcp_lines: u32 = 0;
    let mut pre_ring = [LineSlice { off: 0, len: 0, no_nl: 0 }; 3];
    let mut pre_cnt: usize = 0;
    let mut lcp_done = false;
    let mut skip_next_bs = false;

    while !lcp_done && pa + 64 <= a_end && pb + 64 <= b_end {
        let a0 = v128_load(base.add(pa) as *const v128);
        let mut d_any = v128_xor(a0, v128_load(base.add(pb) as *const v128));
        let mut mask = i8x16_bitmask(i8x16_eq(a0, bs_splat)) as u64;
        let a1 = v128_load(base.add(pa + 16) as *const v128);
        d_any = v128_or(d_any, v128_xor(a1, v128_load(base.add(pb + 16) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a1, bs_splat)) as u64) << 16;
        let a2 = v128_load(base.add(pa + 32) as *const v128);
        d_any = v128_or(d_any, v128_xor(a2, v128_load(base.add(pb + 32) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a2, bs_splat)) as u64) << 32;
        let a3 = v128_load(base.add(pa + 48) as *const v128);
        d_any = v128_or(d_any, v128_xor(a3, v128_load(base.add(pb + 48) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a3, bs_splat)) as u64) << 48;
        let mut limit = 64usize;
        if v128_any_true(d_any) {
            limit = find_diff_64(base, pa, pb);
            lcp_done = true;
            mask &= (1u64 << limit) - 1;
        }
        if skip_next_bs { mask &= !1u64; skip_next_bs = false; }
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            let pos = pa + tz;
            if pos + 1 < pa + limit {
                let nxt = *base.add(pos + 1);
                if nxt == b'n' {
                    let lend = pos + 2;
                    pre_ring[pre_cnt % 3] = LineSlice { off: line_start_a as u32, len: (lend - line_start_a) as u32, no_nl: 0 };
                    pre_cnt += 1; lcp_lines += 1; line_start_a = lend;
                } else if nxt == b'u' || nxt == b'/' { return Err(()); }
                else if nxt == b'\\' {
                    if tz + 1 < 64 { mask &= !(1u64 << (tz + 1)); } else { skip_next_bs = true; }
                }
            } else if !lcp_done && pa + 64 < a_end && pb + 64 < b_end {
                let nxt_a = *base.add(pos + 1);
                if nxt_a == *base.add(pb + 64) {
                    if nxt_a == b'n' {
                        let lend = pos + 2;
                        pre_ring[pre_cnt % 3] = LineSlice { off: line_start_a as u32, len: (lend - line_start_a) as u32, no_nl: 0 };
                        pre_cnt += 1; lcp_lines += 1; line_start_a = lend;
                    } else if nxt_a == b'u' || nxt_a == b'/' { return Err(()); }
                    else if nxt_a == b'\\' { skip_next_bs = true; }
                } else { lcp_done = true; }
            }
            mask &= mask - 1;
        }
        if lcp_done { break; }
        pa += 64; pb += 64;
    }

    if !lcp_done {
        let mut ca = pa;
        let mut cb = pb;
        if skip_next_bs { ca += 1; cb += 1; }
        while ca < a_end && cb < b_end && *base.add(ca) == *base.add(cb) {
            if *base.add(ca) == b'\\' && ca + 1 < a_end && cb + 1 < b_end && *base.add(ca + 1) == *base.add(cb + 1) {
                let nxt = *base.add(ca + 1);
                if nxt == b'n' {
                    let lend = ca + 2;
                    pre_ring[pre_cnt % 3] = LineSlice { off: line_start_a as u32, len: (lend - line_start_a) as u32, no_nl: 0 };
                    pre_cnt += 1; lcp_lines += 1; line_start_a = lend;
                } else if nxt == b'u' || nxt == b'/' { return Err(()); }
                ca += 2; cb += 2; continue;
            }
            ca += 1; cb += 1;
        }
        if ca == a_end && cb == b_end && line_start_a < a_end {
            pre_ring[pre_cnt % 3] = LineSlice { off: line_start_a as u32, len: (a_end - line_start_a) as u32, no_nl: 1 };
            pre_cnt += 1; lcp_lines += 1; line_start_a = a_end;
        }
    }

    let lcp_bytes = line_start_a - a_off;
    let mid_a_start = a_off + lcp_bytes;
    let mid_b_start = b_off + lcp_bytes;
    let keep_pre = pre_cnt.min(3);
    S.ctx_pre_len = keep_pre;
    for k in 0..keep_pre { S.ctx_pre[k] = pre_ring[(pre_cnt - keep_pre + k) % 3]; }
    if mid_a_start == a_end && mid_b_start == b_end {
        S.ctx_suf_len = 0;
        return Ok((lcp_lines, 0, mid_a_start, a_end, mid_b_start, b_end));
    }

    let mut ea = a_end;
    let mut eb = b_end;
    while ea >= mid_a_start + 64 && eb >= mid_b_start + 64 {
        let any = v128_or(
            v128_or(
                v128_xor(v128_load(base.add(ea - 64) as *const v128), v128_load(base.add(eb - 64) as *const v128)),
                v128_xor(v128_load(base.add(ea - 48) as *const v128), v128_load(base.add(eb - 48) as *const v128)),
            ),
            v128_or(
                v128_xor(v128_load(base.add(ea - 32) as *const v128), v128_load(base.add(eb - 32) as *const v128)),
                v128_xor(v128_load(base.add(ea - 16) as *const v128), v128_load(base.add(eb - 16) as *const v128)),
            ),
        );
        if !v128_any_true(any) { ea -= 64; eb -= 64; continue; }
        break;
    }
    while ea > mid_a_start && eb > mid_b_start && *base.add(ea - 1) == *base.add(eb - 1) {
        ea -= 1; eb -= 1;
    }

    let mut suf_a_start = ea;
    let mut suf_b_start = eb;
    while suf_a_start < a_end {
        if is_escaped_line_start(base, mid_a_start, suf_a_start)
            && is_escaped_line_start(base, mid_b_start, suf_b_start)
        {
            break;
        }
        let next_a = next_line_end_fast(base, suf_a_start, a_end)?;
        if next_a == a_end && S.old_bare { suf_a_start = a_end; suf_b_start = b_end; break; }
        let step = next_a - suf_a_start;
        suf_a_start += step; suf_b_start += step;
    }

    let mut suf_lines: u32 = 0;
    S.ctx_suf_len = 0;
    let mut p = suf_a_start;
    while p < a_end {
        let ne = next_line_end_fast(base, p, a_end)?;
        if S.ctx_suf_len < 3 {
            let no_nl = if ne == a_end && S.old_bare { 1 } else { 0 };
            S.ctx_suf[S.ctx_suf_len] = LineSlice { off: p as u32, len: (ne - p) as u32, no_nl };
            S.ctx_suf_len += 1;
        }
        suf_lines += 1; p = ne;
    }

    Ok((lcp_lines, suf_lines, mid_a_start, suf_a_start, mid_b_start, suf_b_start))
}

// Cold helper to find first mismatch byte in a 64B block (keeps hot 64B loop at only 3 live v128 regs!)
#[inline(never)]
unsafe fn find_diff_64(base: *const u8, sa: usize, sb: usize) -> usize {
    let zero = i8x16_splat(0);
    let d0 = v128_xor(v128_load(base.add(sa) as *const v128), v128_load(base.add(sb) as *const v128));
    if v128_any_true(d0) {
        return (i8x16_bitmask(i8x16_ne(d0, zero)) as u32).trailing_zeros() as usize;
    }
    let d1 = v128_xor(v128_load(base.add(sa + 16) as *const v128), v128_load(base.add(sb + 16) as *const v128));
    if v128_any_true(d1) {
        return 16 + (i8x16_bitmask(i8x16_ne(d1, zero)) as u32).trailing_zeros() as usize;
    }
    let d2 = v128_xor(v128_load(base.add(sa + 32) as *const v128), v128_load(base.add(sb + 32) as *const v128));
    if v128_any_true(d2) {
        return 32 + (i8x16_bitmask(i8x16_ne(d2, zero)) as u32).trailing_zeros() as usize;
    }
    let d3 = v128_xor(v128_load(base.add(sa + 48) as *const v128), v128_load(base.add(sb + 48) as *const v128));
    48 + (i8x16_bitmask(i8x16_ne(d3, zero)) as u32).trailing_zeros() as usize
}

// ============================================================================
// Cold Wide Resync (only ~5% of edits: lazy moved-block scan FIRST, hash ONLY if needed!)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn resync_wide_escaped(
    base: *const u8,
    a0: usize, a1: usize, a2: usize, a3: usize,
    mid_a_end: usize,
    b0: usize, b1: usize, b2: usize, b3: usize,
    mid_b_end: usize,
    na: &mut usize,
    nb: &mut usize,
) -> Result<(usize, usize), ()> {
    const W: usize = 48;
    let mut wa_off = MaybeUninit::<[usize; W + 1]>::uninit();
    let mut wb_off = MaybeUninit::<[usize; W + 1]>::uninit();
    let wa = wa_off.as_mut_ptr() as *mut usize;
    let wb = wb_off.as_mut_ptr() as *mut usize;
    *wa = a0; *wa.add(1) = a1; *wa.add(2) = a2; *wa.add(3) = a3;
    *wb = b0; *wb.add(1) = b1; *wb.add(2) = b2; *wb.add(3) = b3;
    let mut cnt_a = if a3 > a2 { 3 } else if a2 > a1 { 2 } else if a1 > a0 { 1 } else { 0 };
    let mut cnt_b = if b3 > b2 { 3 } else if b2 > b1 { 2 } else if b1 > b0 { 1 } else { 0 };
    let mut pa = *wa.add(cnt_a);
    let mut pb = *wb.add(cnt_b);

    let mut best_da = 0usize;
    let mut best_db = 0usize;
    let mut found = false;

    // Lazy 1-by-1 moved-block / run-grow-shrink scan (0 hashes! stops at exact block length!)
    let has_b0 = b0 + 16 <= mid_b_end;
    let has_a0 = a0 + 16 <= mid_a_end;
    let has_b1 = cnt_b >= 1 && b1 + 16 <= mid_b_end;
    let has_a1 = cnt_a >= 1 && a1 + 16 <= mid_a_end;
    let vb0 = if has_b0 { v128_load(base.add(b0) as *const v128) } else { i8x16_splat(0) };
    let va0 = if has_a0 { v128_load(base.add(a0) as *const v128) } else { i8x16_splat(0) };
    let vb1 = if has_b1 { v128_load(base.add(b1) as *const v128) } else { i8x16_splat(0) };
    let va1 = if has_a1 { v128_load(base.add(a1) as *const v128) } else { i8x16_splat(0) };

    for step in 4..=36 {
        if cnt_a < step && pa < mid_a_end {
            let ne = next_line_end_fast(base, pa, mid_a_end)?;
            cnt_a += 1; *wa.add(cnt_a) = ne; pa = ne;
            if pa + 16 <= mid_a_end {
                let va = v128_load(base.add(pa) as *const v128);
                if has_b0 && !v128_any_true(v128_xor(va, vb0)) { best_da = cnt_a; best_db = 0; found = true; break; }
                if has_b1 && !v128_any_true(v128_xor(va, vb1)) { best_da = cnt_a; best_db = 1; found = true; break; }
            } else if pa < mid_a_end && sync_hit_8(base, pa, mid_a_end, b0, mid_b_end) {
                best_da = cnt_a; best_db = 0; found = true; break;
            }
        }
        if cnt_b < step && pb < mid_b_end {
            let ne = next_line_end_fast(base, pb, mid_b_end)?;
            cnt_b += 1; *wb.add(cnt_b) = ne; pb = ne;
            if pb + 16 <= mid_b_end {
                let vb = v128_load(base.add(pb) as *const v128);
                if has_a0 && !v128_any_true(v128_xor(vb, va0)) { best_da = 0; best_db = cnt_b; found = true; break; }
                if has_a1 && !v128_any_true(v128_xor(vb, va1)) { best_da = 1; best_db = cnt_b; found = true; break; }
            } else if pb < mid_b_end && sync_hit_8(base, a0, mid_a_end, pb, mid_b_end) {
                best_da = 0; best_db = cnt_b; found = true; break;
            }
        }
        if pa >= mid_a_end && pb >= mid_b_end { break; }
    }

    if !found {
        while cnt_a < W && pa < mid_a_end {
            let ne = next_line_end_fast(base, pa, mid_a_end)?;
            cnt_a += 1; *wa.add(cnt_a) = ne; pa = ne;
        }
        while cnt_b < W && pb < mid_b_end {
            let ne = next_line_end_fast(base, pb, mid_b_end)?;
            cnt_b += 1; *wb.add(cnt_b) = ne; pb = ne;
        }
        best_da = cnt_a;
        best_db = cnt_b;
        if cnt_a >= 2 && cnt_b >= 2 {
            let mut wa_hash = MaybeUninit::<[u32; W]>::uninit();
            let mut wb_hash = MaybeUninit::<[u32; W]>::uninit();
            let wha = wa_hash.as_mut_ptr() as *mut u32;
            let whb = wb_hash.as_mut_ptr() as *mut u32;
            for k in 0..cnt_a { *wha.add(k) = hash_line(base.add(*wa.add(k)), *wa.add(k + 1) - *wa.add(k)); }
            for k in 0..cnt_b { *whb.add(k) = hash_line(base.add(*wb.add(k)), *wb.add(k + 1) - *wb.add(k)); }
            let mut mini_ht = [0xFFu8; 128];
            let mut pair_ha = MaybeUninit::<[u32; W]>::uninit();
            let pha = pair_ha.as_mut_ptr() as *mut u32;
            for da in 0..(cnt_a - 1) {
                let ph = (*wha.add(da)).wrapping_mul(0x9e3779b1) ^ *wha.add(da + 1);
                *pha.add(da) = ph;
                let mut s = (ph as usize) & 127;
                while mini_ht[s] != 0xFF { s = (s + 1) & 127; }
                mini_ht[s] = da as u8;
            }
            let mut best_sum = usize::MAX;
            for db in 0..(cnt_b - 1) {
                if db >= best_sum { break; }
                let ph = (*whb.add(db)).wrapping_mul(0x9e3779b1) ^ *whb.add(db + 1);
                let mut s = (ph as usize) & 127;
                while mini_ht[s] != 0xFF {
                    let da = mini_ht[s] as usize;
                    if da + db < best_sum
                        && *pha.add(da) == ph
                        && *wha.add(da) == *whb.add(db)
                        && (*wa.add(da + 1) - *wa.add(da)) == (*wb.add(db + 1) - *wb.add(db))
                        && *wha.add(da + 1) == *whb.add(db + 1)
                        && (*wa.add(da + 2) - *wa.add(da + 1)) == (*wb.add(db + 2) - *wb.add(db + 1))
                        && bytes_eq(base.add(*wa.add(da)), base.add(*wb.add(db)), *wa.add(da + 1) - *wa.add(da))
                        && bytes_eq(base.add(*wa.add(da + 1)), base.add(*wb.add(db + 1)), *wa.add(da + 2) - *wa.add(da + 1))
                    {
                        best_sum = da + db; best_da = da; best_db = db;
                    }
                    s = (s + 1) & 127;
                }
            }
        }
    }

    for k in 0..best_da {
        let s = *wa.add(k);
        push_ida_checked(na, intern_side(s, *wa.add(k + 1) - s, 1)?)?;
    }
    for k in 0..best_db {
        let s = *wb.add(k);
        push_idb_checked(nb, intern_side(s, *wb.add(k + 1) - s, 2)?)?;
    }
    Ok((*wa.add(best_da), *wb.add(best_db)))
}

// Fast register-passing side intern (no S.* global reloads, no bounds/grow checks in hot path!)
#[inline(always)]
unsafe fn intern_side_direct(
    base: *const u8,
    ht: *mut u64,
    meta: *mut u32,
    cnts: *mut u8,
    num_ids: &mut u32,
    off: usize,
    len: usize,
    mode: u8,
) -> Result<u16, ()> {
    if len > MAX_FAST_LEN {
        return Err(());
    }
    let ptr = base.add(off);
    let h = hash_line(ptr, len);
    let tag = h & 0xFFFF_0000;
    let len32 = len as u32;
    let mut slot = (h as usize) & HT_MASK;
    loop {
        let sv = *ht.add(slot);
        let lo = sv as u32;
        if lo == 0 {
            *num_ids += 1;
            let id = *num_ids;
            let m = ((off as u32) << 10) | len32;
            *meta.add(id as usize) = m;
            *cnts.add(id as usize) = if mode == 1 { 1 } else { 4 };
            *ht.add(slot) = ((m as u64) << 32) | ((tag | id) as u64);
            return Ok(id as u16);
        }
        if (lo & 0xFFFF_0000) == tag {
            let m = (sv >> 32) as u32;
            if (m & 1023) == len32 && eq_fast(ptr, base.add((m >> 10) as usize), len) {
                let id = (lo & 0xFFFF) as usize;
                let c = cnts.add(id);
                let cur = *c;
                let mut ca = cur & 3;
                let mut cb = (cur >> 2) & 3;
                if mode == 1 {
                    if ca < 2 { ca += 1; }
                } else if cb < 2 {
                    cb += 1;
                }
                *c = (cb << 2) | ca;
                return Ok(id as u16);
            }
        }
        slot = (slot + 1) & HT_MASK;
    }
}

// ============================================================================
// Ultra-Compact Pre-Loaded SIMD Register-Only Resync (~1.3 KB in WASM!)
// Returns (new_ca, new_cb, grew_tables)
// ============================================================================
#[inline(never)]
unsafe fn resync_fast_escaped(
    base: *const u8,
    ca: usize,
    mid_a_end: usize,
    cb: usize,
    mid_b_end: usize,
    ht_p: *mut u64,
    meta_p: *mut u32,
    cnts_p: *mut u8,
    ida_p: *mut u16,
    idb_p: *mut u16,
    na: &mut usize,
    nb: &mut usize,
    num_ids: &mut u32,
) -> Result<(usize, usize, bool), ()> {
    let a1 = if ca < mid_a_end { next_line_end_fast(base, ca, mid_a_end)? } else { ca };
    let b1 = if cb < mid_b_end { next_line_end_fast(base, cb, mid_b_end)? } else { cb };

    let mut da = 0usize;
    let mut db = 0usize;
    let mut a2 = a1;
    let mut b2 = b1;
    let mut a3 = a1;
    let mut b3 = b1;

    if a1 + 16 <= mid_a_end && b1 + 16 <= mid_b_end {
        let va0 = v128_load(base.add(ca) as *const v128);
        let vb0 = v128_load(base.add(cb) as *const v128);
        let va1 = v128_load(base.add(a1) as *const v128);
        let vb1 = v128_load(base.add(b1) as *const v128);

        if !v128_any_true(v128_xor(va1, vb1)) {
            da = 1; db = 1;
        } else if !v128_any_true(v128_xor(va1, vb0)) {
            da = 1;
        } else if !v128_any_true(v128_xor(va0, vb1)) {
            db = 1;
        } else {
            a2 = next_line_end_fast(base, a1, mid_a_end)?;
            b2 = next_line_end_fast(base, b1, mid_b_end)?;
            if a2 + 16 <= mid_a_end && b2 + 16 <= mid_b_end {
                let va2 = v128_load(base.add(a2) as *const v128);
                let vb2 = v128_load(base.add(b2) as *const v128);
                if !v128_any_true(v128_xor(va1, vb2)) {
                    da = 1; db = 2;
                } else if !v128_any_true(v128_xor(va2, vb0)) {
                    da = 2;
                } else if !v128_any_true(v128_xor(va0, vb2)) {
                    db = 2;
                } else if !v128_any_true(v128_xor(va2, vb1)) {
                    da = 2; db = 1;
                } else if !v128_any_true(v128_xor(va2, vb2)) {
                    da = 2; db = 2;
                } else {
                    a3 = next_line_end_fast(base, a2, mid_a_end)?;
                    b3 = next_line_end_fast(base, b2, mid_b_end)?;
                    if a3 + 16 <= mid_a_end && b3 + 16 <= mid_b_end {
                        let va3 = v128_load(base.add(a3) as *const v128);
                        let vb3 = v128_load(base.add(b3) as *const v128);
                        if !v128_any_true(v128_xor(va3, vb0)) {
                            da = 3;
                        } else if !v128_any_true(v128_xor(va0, vb3)) {
                            db = 3;
                        } else if !v128_any_true(v128_xor(va1, vb3)) {
                            da = 1; db = 3;
                        } else if !v128_any_true(v128_xor(va3, vb1)) {
                            da = 3; db = 1;
                        } else {
                            S.num_ids = *num_ids;
                            let (ra, rb) = resync_wide_escaped(base, ca, a1, a2, a3, mid_a_end, cb, b1, b2, b3, mid_b_end, na, nb)?;
                            *num_ids = S.num_ids;
                            return Ok((ra, rb, true));
                        }
                    } else {
                        S.num_ids = *num_ids;
                        let (ra, rb) = resync_wide_escaped(base, ca, a1, a2, a3, mid_a_end, cb, b1, b2, b3, mid_b_end, na, nb)?;
                        *num_ids = S.num_ids;
                        return Ok((ra, rb, true));
                    }
                }
            } else {
                S.num_ids = *num_ids;
                let (ra, rb) = resync_wide_escaped(base, ca, a1, a2, a2, mid_a_end, cb, b1, b2, b2, mid_b_end, na, nb)?;
                *num_ids = S.num_ids;
                return Ok((ra, rb, true));
            }
        }
    } else {
        if a1 > ca && b1 > cb && a1 < mid_a_end && b1 < mid_b_end && sync_hit_8(base, a1, mid_a_end, b1, mid_b_end) {
            da = 1; db = 1;
        } else if a1 > ca && a1 < mid_a_end && cb < mid_b_end && sync_hit_8(base, a1, mid_a_end, cb, mid_b_end) {
            da = 1;
        } else if b1 > cb && ca < mid_a_end && b1 < mid_b_end && sync_hit_8(base, ca, mid_a_end, b1, mid_b_end) {
            db = 1;
        } else {
            S.num_ids = *num_ids;
            let (ra, rb) = resync_wide_escaped(base, ca, a1, a1, a1, mid_a_end, cb, b1, b1, b1, mid_b_end, na, nb)?;
            *num_ids = S.num_ids;
            return Ok((ra, rb, true));
        }
    }

    let ao = [ca, a1, a2, a3];
    let bo = [cb, b1, b2, b3];
    let mut cur_na = *na;
    for k in 0..da {
        let s = ao[k];
        *ida_p.add(cur_na) = intern_side_direct(base, ht_p, meta_p, cnts_p, num_ids, s, ao[k + 1] - s, 1)?;
        cur_na += 1;
    }
    *na = cur_na;
    let mut cur_nb = *nb;
    for k in 0..db {
        let s = bo[k];
        *idb_p.add(cur_nb) = intern_side_direct(base, ht_p, meta_p, cnts_p, num_ids, s, bo[k + 1] - s, 2)?;
        cur_nb += 1;
    }
    *nb = cur_nb;
    Ok((ao[da], bo[db], false))
}

// ============================================================================
// HOT LOOP: 64B SIMD Block-Sync with CRLF Shortcut + Compact u16/meta4 Intern
// ============================================================================
#[inline(never)]
unsafe fn scan_and_block_sync_escaped(
    a_off: usize,
    a_end: usize,
    b_off: usize,
    b_end: usize,
) -> Result<(u32, u32, usize, usize, usize, usize), ()> {
    if a_end > MAX_FAST_OFF || b_end > MAX_FAST_OFF {
        return Err(());
    }
    let (lcp_lines, suf_lines, mid_a_start, mid_a_end, mid_b_start, mid_b_end) =
        trim_outer_lcp_lcs_escaped(a_off, a_end, b_off, b_end)?;
    if mid_a_start == mid_a_end && mid_b_start == mid_b_end {
        return Ok((lcp_lines, suf_lines, 0, 0, 0, 0));
    }

    let base = S.txt_base as *const u8;
    core::ptr::write_bytes(S.ht_ptr as *mut u8, 0, HT_BYTES);
    S.num_ids = 0;

    let mut na: usize = 0;
    let mut nb: usize = 0;
    let mut nruns: usize = 0;
    let mut total_synced: usize = 0;

    if mid_a_start == mid_a_end {
        let mut p = mid_b_start;
        while p < mid_b_end {
            let ne = next_line_end_fast(base, p, mid_b_end)?;
            push_idb_checked(&mut nb, intern_side(p, ne - p, 2)?)?;
            p = ne;
        }
        return Ok((lcp_lines, suf_lines, 0, nb, 0, 0));
    }
    if mid_b_start == mid_b_end {
        let mut p = mid_a_start;
        while p < mid_a_end {
            let ne = next_line_end_fast(base, p, mid_a_end)?;
            push_ida_checked(&mut na, intern_side(p, ne - p, 1)?)?;
            p = ne;
        }
        return Ok((lcp_lines, suf_lines, na, 0, 0, 0));
    }

    let bs_splat = i8x16_splat(b'\\' as i8);

    let mut ca = mid_a_start;
    let mut cb = mid_b_start;

    let ht_p = S.ht_ptr as *mut u64;
    let mut meta_p = S.meta_ptr as *mut u32;
    let mut cnts_p = S.cnt_ptr as *mut u8;
    let mut ida_p = S.ida_ptr as *mut u16;
    let mut idb_p = S.idb_ptr as *mut u16;
    let mut safe_lim = (S.id_cap.min(S.ida_cap).min(S.idb_cap).min(HT_MAX_IDS as usize)).saturating_sub(64);

    let mut num_ids = S.num_ids;
    while ca < mid_a_end && cb < mid_b_end {
        if *base.add(ca) == *base.add(cb) {
            let run_start_a = na;
            let run_start_b = nb;
            let mut lsa = ca;
            let mut lsb = cb;
            let mut sa = ca;
            let mut sb = cb;
            let mut diverged = false;
            let mut skip_bs = false;

            while !diverged && sa + 64 <= mid_a_end && sb + 64 <= mid_b_end {
                let mx = na.max(nb).max(num_ids as usize);
                if mx >= safe_lim {
                    S.num_ids = num_ids;
                    if (num_ids as usize) + 64 >= HT_MAX_IDS as usize || na + 64 >= MAX_FAST_LINES || nb + 64 >= MAX_FAST_LINES {
                        return Err(());
                    }
                    if na + 64 >= S.ida_cap { grow_ida(na); ida_p = S.ida_ptr as *mut u16; }
                    if nb + 64 >= S.idb_cap { grow_idb(nb); idb_p = S.idb_ptr as *mut u16; }
                    if (num_ids as usize) + 64 >= S.id_cap {
                        grow_ids();
                        meta_p = S.meta_ptr as *mut u32;
                        cnts_p = S.cnt_ptr as *mut u8;
                    }
                    safe_lim = (S.id_cap.min(S.ida_cap).min(S.idb_cap).min(HT_MAX_IDS as usize)).saturating_sub(64);
                }

                let a0 = v128_load(base.add(sa) as *const v128);
                let mut d_any = v128_xor(a0, v128_load(base.add(sb) as *const v128));
                let mut bs_mask = i8x16_bitmask(i8x16_eq(a0, bs_splat)) as u64;

                let a1 = v128_load(base.add(sa + 16) as *const v128);
                d_any = v128_or(d_any, v128_xor(a1, v128_load(base.add(sb + 16) as *const v128)));
                bs_mask |= (i8x16_bitmask(i8x16_eq(a1, bs_splat)) as u64) << 16;

                let a2 = v128_load(base.add(sa + 32) as *const v128);
                d_any = v128_or(d_any, v128_xor(a2, v128_load(base.add(sb + 32) as *const v128)));
                bs_mask |= (i8x16_bitmask(i8x16_eq(a2, bs_splat)) as u64) << 32;

                let a3 = v128_load(base.add(sa + 48) as *const v128);
                d_any = v128_or(d_any, v128_xor(a3, v128_load(base.add(sb + 48) as *const v128)));
                bs_mask |= (i8x16_bitmask(i8x16_eq(a3, bs_splat)) as u64) << 48;

                let mut limit = 64usize;
                if v128_any_true(d_any) {
                    limit = find_diff_64(base, sa, sb);
                    diverged = true;
                    bs_mask &= (1u64 << limit) - 1;
                }
                if skip_bs {
                    bs_mask &= !1u64;
                    skip_bs = false;
                }

                // Fast branchless-boundary path when !diverged (90% of blocks!): bits 0..62 guaranteed +1 < 64
                if !diverged {
                    let bit63 = (bs_mask >> 63) != 0;
                    bs_mask &= !(1u64 << 63);
                    while bs_mask != 0 {
                        let tz = bs_mask.trailing_zeros() as usize;
                        let pos = sa + tz;
                        let nxt = *base.add(pos + 1);
                        let mut lend = 0usize;
                        if nxt == b'n' {
                            lend = pos + 2;
                        } else if nxt == b'r' {
                            if tz < 61 && *base.add(pos + 2) == b'\\' && *base.add(pos + 3) == b'n' {
                                bs_mask &= !(1u64 << (tz + 2));
                                lend = pos + 4;
                            }
                        } else if nxt == b'u' || nxt == b'/' {
                            S.num_ids = num_ids; return Err(());
                        } else if nxt == b'\\' {
                            if tz + 1 < 63 { bs_mask &= !(1u64 << (tz + 1)); }
                            else if tz == 62 { /* bit 63 is escaped backslash; ignore below */ }
                        }
                        if lend != 0 {
                            let llen = lend - lsa;
                            if llen > MAX_FAST_LEN { S.num_ids = num_ids; return Err(()); }
                            let id = intern_synced_fast(base, ht_p, meta_p, cnts_p, &mut num_ids, lsa as u32, llen as u32);
                            *ida_p.add(na) = id; *idb_p.add(nb) = id;
                            na += 1; nb += 1; lsb += llen; lsa = lend;
                        }
                        bs_mask &= bs_mask - 1;
                    }
                    // Handle rare backslash at byte 63
                    if bit63 {
                        let mut bs_before = 0usize;
                        let mut k = sa + 63;
                        while k > lsa && *base.add(k - 1) == b'\\' { bs_before += 1; k -= 1; }
                        if (bs_before & 1) == 0 && sa + 64 < mid_a_end && sb + 64 < mid_b_end {
                            let nxt_a = *base.add(sa + 64);
                            if nxt_a == *base.add(sb + 64) {
                                if nxt_a == b'n' {
                                    let lend = sa + 65;
                                    let llen = lend - lsa;
                                    if llen > MAX_FAST_LEN { S.num_ids = num_ids; return Err(()); }
                                    let id = intern_synced_fast(base, ht_p, meta_p, cnts_p, &mut num_ids, lsa as u32, llen as u32);
                                    *ida_p.add(na) = id; *idb_p.add(nb) = id;
                                    na += 1; nb += 1; lsb += llen; lsa = lend;
                                } else if nxt_a == b'u' || nxt_a == b'/' {
                                    S.num_ids = num_ids; return Err(());
                                } else if nxt_a == b'\\' { skip_bs = true; }
                            } else { diverged = true; }
                        }
                    }
                    if diverged { break; }
                    sa += 64; sb += 64;
                    continue;
                }

                // Diverged block (10% of blocks): handle lines strictly before `limit`
                while bs_mask != 0 {
                    let tz = bs_mask.trailing_zeros() as usize;
                    let pos = sa + tz;
                    let mut lend = 0usize;
                    if pos + 1 < sa + limit {
                        let nxt = *base.add(pos + 1);
                        if nxt == b'n' {
                            lend = pos + 2;
                        } else if nxt == b'r' {
                            if pos + 3 < sa + limit && *base.add(pos + 2) == b'\\' && *base.add(pos + 3) == b'n' {
                                bs_mask &= !(1u64 << (tz + 2));
                                lend = pos + 4;
                            }
                        } else if nxt == b'u' || nxt == b'/' {
                            S.num_ids = num_ids; return Err(());
                        } else if nxt == b'\\' {
                            if tz + 1 < 64 { bs_mask &= !(1u64 << (tz + 1)); }
                        }
                    }
                    if lend != 0 {
                        let llen = lend - lsa;
                        if llen > MAX_FAST_LEN { S.num_ids = num_ids; return Err(()); }
                        let id = intern_synced_fast(base, ht_p, meta_p, cnts_p, &mut num_ids, lsa as u32, llen as u32);
                        *ida_p.add(na) = id; *idb_p.add(nb) = id;
                        na += 1; nb += 1; lsb += llen; lsa = lend;
                    }
                    bs_mask &= bs_mask - 1;
                }
                break;
            }

            if !diverged {
                S.num_ids = num_ids;
                if skip_bs { sa += 1; sb += 1; }
                while sa < mid_a_end && sb < mid_b_end && *base.add(sa) == *base.add(sb) {
                    if *base.add(sa) == b'\\' && sa + 1 < mid_a_end && sb + 1 < mid_b_end && *base.add(sa + 1) == *base.add(sb + 1) {
                        let nxt = *base.add(sa + 1);
                        if nxt == b'n' {
                            let lend = sa + 2;
                            let llen = lend - lsa;
                            let id = intern_side(lsa, llen, 3)?;
                            push_ida_checked(&mut na, id)?; push_idb_checked(&mut nb, id)?;
                            lsb += llen; lsa = lend;
                        } else if nxt == b'u' || nxt == b'/' { return Err(()); }
                        sa += 2; sb += 2; continue;
                    }
                    sa += 1; sb += 1;
                }
                if sa == mid_a_end && sb == mid_b_end && lsa < mid_a_end {
                    let llen = mid_a_end - lsa;
                    let id = intern_side(lsa, llen, 3)?;
                    push_ida_checked(&mut na, id)?; push_idb_checked(&mut nb, id)?;
                    lsa = mid_a_end; lsb = mid_b_end;
                }
                num_ids = S.num_ids;
                meta_p = S.meta_ptr as *mut u32;
                cnts_p = S.cnt_ptr as *mut u8;
                ida_p = S.ida_ptr as *mut u16;
                idb_p = S.idb_ptr as *mut u16;
                safe_lim = (S.id_cap.min(S.ida_cap).min(S.idb_cap).min(HT_MAX_IDS as usize)).saturating_sub(64);
            }

            let rlen = na - run_start_a;
            if rlen > 0 {
                push_run(&mut nruns, run_start_a, run_start_b, rlen);
                total_synced += rlen;
                ca = lsa; cb = lsb;
                if ca >= mid_a_end || cb >= mid_b_end { break; }
            }
        }

        // Ensure room for up to 6 lines before calling fast direct resync
        if na.max(nb).max(num_ids as usize) >= safe_lim {
            S.num_ids = num_ids;
            if (num_ids as usize) + 64 >= HT_MAX_IDS as usize || na + 64 >= MAX_FAST_LINES || nb + 64 >= MAX_FAST_LINES {
                return Err(());
            }
            if na + 64 >= S.ida_cap { grow_ida(na); ida_p = S.ida_ptr as *mut u16; }
            if nb + 64 >= S.idb_cap { grow_idb(nb); idb_p = S.idb_ptr as *mut u16; }
            if (num_ids as usize) + 64 >= S.id_cap { grow_ids(); meta_p = S.meta_ptr as *mut u32; cnts_p = S.cnt_ptr as *mut u8; }
            safe_lim = (S.id_cap.min(S.ida_cap).min(S.idb_cap).min(HT_MAX_IDS as usize)).saturating_sub(64);
        }

        let (nca, ncb, grew) = resync_fast_escaped(
            base, ca, mid_a_end, cb, mid_b_end,
            ht_p, meta_p, cnts_p, ida_p, idb_p,
            &mut na, &mut nb, &mut num_ids,
        )?;
        if grew {
            meta_p = S.meta_ptr as *mut u32;
            cnts_p = S.cnt_ptr as *mut u8;
            ida_p = S.ida_ptr as *mut u16;
            idb_p = S.idb_ptr as *mut u16;
            safe_lim = (S.id_cap.min(S.ida_cap).min(S.idb_cap).min(HT_MAX_IDS as usize)).saturating_sub(64);
        }
        if nca == ca && ncb == cb { break; }
        ca = nca; cb = ncb;
    }
    S.num_ids = num_ids;

    while ca < mid_a_end {
        let ne = next_line_end_fast(base, ca, mid_a_end)?;
        push_ida_checked(&mut na, intern_side(ca, ne - ca, 1)?)?;
        ca = ne;
    }
    while cb < mid_b_end {
        let ne = next_line_end_fast(base, cb, mid_b_end)?;
        push_idb_checked(&mut nb, intern_side(cb, ne - cb, 2)?)?;
        cb = ne;
    }

    Ok((lcp_lines, suf_lines, na, nb, nruns, total_synced))
}

// ============================================================================
// Cold Patience-LIS Fallback (u16 fast path)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn rebuild_runs_via_patience_lis(na: usize, nb: usize) -> usize {
    let ida = S.ida_ptr as *const u16;
    let idb = S.idb_ptr as *const u16;
    let cnts = S.cnt_ptr as *const u8;
    let saved_heap = S.heap_end;
    let num_ids = (S.num_ids as usize) + 1;
    let b_pos_ptr = bump_alloc(num_ids * 4, 16) as *mut u32;
    core::ptr::write_bytes(b_pos_ptr as *mut u8, 0xFF, num_ids * 4);

    for j in 0..nb {
        let id = *idb.add(j) as usize;
        if *cnts.add(id) == 5 { *b_pos_ptr.add(id) = j as u32; }
    }
    let max_pairs = na.min(nb);
    let pairs_a = bump_alloc((max_pairs + 1) * 4, 16) as *mut u32;
    let pairs_b = bump_alloc((max_pairs + 1) * 4, 16) as *mut u32;
    let mut npairs = 0usize;
    for i in 0..na {
        let id = *ida.add(i) as usize;
        let bj = *b_pos_ptr.add(id);
        if bj != 0xFFFF_FFFF {
            *pairs_a.add(npairs) = i as u32;
            *pairs_b.add(npairs) = bj;
            npairs += 1;
        }
    }
    if npairs == 0 { S.heap_end = saved_heap; return 0; }

    let tails = bump_alloc(npairs * 4, 16) as *mut u32;
    let tail_idx = bump_alloc(npairs * 4, 16) as *mut u32;
    let prev = bump_alloc(npairs * 4, 16) as *mut i32;
    let mut tlen = 0usize;
    for idx in 0..npairs {
        let bj = *pairs_b.add(idx);
        let mut lo = 0usize;
        let mut hi = tlen;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if *tails.add(mid) < bj { lo = mid + 1; } else { hi = mid; }
        }
        *tails.add(lo) = bj;
        *tail_idx.add(lo) = idx as u32;
        if lo == tlen { tlen += 1; }
        *prev.add(idx) = if lo > 0 { *tail_idx.add(lo - 1) as i32 } else { -1 };
    }

    let lis_a = bump_alloc(tlen * 4, 16) as *mut u32;
    let lis_b = bump_alloc(tlen * 4, 16) as *mut u32;
    let after_tmp = S.heap_end;
    let mut cur = *tail_idx.add(tlen - 1) as i32;
    let mut k = tlen;
    while cur >= 0 {
        k -= 1;
        *lis_a.add(k) = *pairs_a.add(cur as usize);
        *lis_b.add(k) = *pairs_b.add(cur as usize);
        cur = *prev.add(cur as usize);
    }

    let mut nruns = 0usize;
    let mut pi: i32 = -1;
    let mut pj: i32 = -1;
    let mut cra = 0usize;
    let mut crb = 0usize;
    let mut crl = 0usize;
    let emit_m = |nruns: &mut usize, cra: &mut usize, crb: &mut usize, crl: &mut usize, ma: usize, mb: usize| {
        if *crl > 0 && *cra + *crl == ma && *crb + *crl == mb { *crl += 1; }
        else { if *crl > 0 { push_run(nruns, *cra, *crb, *crl); } *cra = ma; *crb = mb; *crl = 1; }
    };
    for idx in 0..=tlen {
        let (ni, nj) = if idx < tlen { (*lis_a.add(idx) as usize, *lis_b.add(idx) as usize) } else { (na, nb) };
        let mut fi = (pi + 1) as usize;
        let mut fj = (pj + 1) as usize;
        while fi < ni && fj < nj && *ida.add(fi) == *idb.add(fj) {
            emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, fi, fj);
            fi += 1; fj += 1;
        }
        let mut bi = ni;
        let mut bj = nj;
        while bi > fi && bj > fj && *ida.add(bi - 1) == *idb.add(bj - 1) { bi -= 1; bj -= 1; }
        while bi < ni {
            emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, bi, bj);
            bi += 1; bj += 1;
        }
        if idx < tlen { emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, ni, nj); }
        pi = ni as i32; pj = nj as i32;
    }
    if crl > 0 { push_run(&mut nruns, cra, crb, crl); }
    if S.heap_end == after_tmp { S.heap_end = saved_heap; }
    nruns
}

// ============================================================================
// Stage 2A: Run-Collapsed Exact Kadane-Phi (uses overlaid segs inside HT!)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn grow_segs(len: usize) {
    let new_cap = S.segs_cap * 2;
    let new_ptr = bump_alloc(new_cap * 8, 16);
    core::ptr::copy_nonoverlapping(S.segs_ptr as *const CertSeg, new_ptr as *mut CertSeg, len);
    S.segs_ptr = new_ptr;
    S.segs_cap = new_cap;
}

#[inline(always)]
unsafe fn push_seg(len: &mut usize, a_start: usize, b_start: usize, slen: usize, after_m: usize) {
    if *len >= S.segs_cap { grow_segs(*len); }
    *((S.segs_ptr as *mut CertSeg).add(*len)) = CertSeg {
        a_start: a_start as u16,
        b_start: b_start as u16,
        len: slen as u16,
        after_m: after_m.min(65535) as u16,
    };
    *len += 1;
}

#[inline(never)]
unsafe fn compute_certified_splits(na: usize, nb: usize, nruns: usize) -> (usize, usize) {
    if nruns == 0 { return (0, 0); }
    let ida = S.ida_ptr as *const u16;
    let idb = S.idb_ptr as *const u16;
    let cnts = S.cnt_ptr as *const u8;
    let runs = S.runs_ptr as *mut MatchRun;

    let mut pa = 0usize;
    let mut pb = 0usize;
    let mut la_prev: i32 = 0;
    let mut lb_prev: i32 = 0;
    let mut w_prev: i32 = 0;

    for r in 0..nruns {
        let run = &mut *runs.add(r);
        let sa = run.a_start as usize;
        let sb = run.b_start as usize;
        let rlen = run.len as usize;

        let mut ua: i32 = 0;
        let mut x = pa;
        while x < sa {
            if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ua += 1; }
            x += 1;
        }
        let mut ub: i32 = 0;
        let mut y = pb;
        while y < sb {
            if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { ub += 1; }
            y += 1;
        }
        let mut wr: i32 = 0;
        let end_x = sa + rlen;
        x = sa;
        while x + 4 <= end_x {
            let c0 = (*cnts.add(*ida.add(x) as usize) == 5) as i32;
            let c1 = (*cnts.add(*ida.add(x + 1) as usize) == 5) as i32;
            let c2 = (*cnts.add(*ida.add(x + 2) as usize) == 5) as i32;
            let c3 = (*cnts.add(*ida.add(x + 3) as usize) == 5) as i32;
            wr += c0 + c1 + c2 + c3;
            x += 4;
        }
        while x < end_x {
            wr += (*cnts.add(*ida.add(x) as usize) == 5) as i32;
            x += 1;
        }

        let la = if r == 0 { ua } else { (la_prev - w_prev).max(0) + ua };
        let lb = if r == 0 { ub } else { (lb_prev - w_prev).max(0) + ub };
        run.u_a = ua as u16;
        run.u_b = ub as u16;
        run.w = wr as u16;
        run.la = la as u16;
        run.lb = lb as u16;
        la_prev = la; lb_prev = lb; w_prev = wr;
        pa = end_x; pb = sb + rlen;
    }

    let mut ua_tail: i32 = 0;
    let mut x = pa;
    while x < na { if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ua_tail += 1; } x += 1; }
    let mut ub_tail: i32 = 0;
    let mut y = pb;
    while y < nb { if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { ub_tail += 1; } y += 1; }

    let mut nsegs = 0usize;
    let mut rb_end = ub_tail;
    let mut ra_end = ua_tail;
    let mut gap_m: usize = 0;

    let mut r = nruns;
    while r > 0 {
        r -= 1;
        let run = *runs.add(r);
        let wr = run.w as i32;
        let rla = run.la as i32;
        let rlb = run.lb as i32;
        let rlen = run.len as usize;
        let mut certified = false;
        if wr > 0 && rla + rb_end <= wr && rlb + ra_end <= wr {
            let p_lo = 0.max(rla - 1).max(rlb - 1);
            let p_hi = (wr - 1).min(wr - rb_end).min(wr - ra_end);
            if p_lo <= p_hi {
                let sa = run.a_start as usize;
                let sb = run.b_start as usize;
                let mut first_off = 0usize;
                let mut last_off = rlen - 1;
                if p_lo == 0 && p_hi == wr - 1 {
                    while first_off < rlen && *cnts.add(*ida.add(sa + first_off) as usize) != 5 {
                        first_off += 1;
                    }
                    while last_off > first_off && *cnts.add(*ida.add(sa + last_off) as usize) != 5 {
                        last_off -= 1;
                    }
                } else {
                    let mut u_idx = 0i32;
                    for off in 0..rlen {
                        if *cnts.add(*ida.add(sa + off) as usize) == 5 {
                            if u_idx == p_lo { first_off = off; }
                            if u_idx == p_hi { last_off = off; break; }
                            u_idx += 1;
                        }
                    }
                }
                let after_m = gap_m + (rlen - 1 - last_off);
                push_seg(&mut nsegs, sa + first_off, sb + first_off, last_off - first_off + 1, after_m);
                gap_m = first_off;
                certified = true;
            }
        }
        if !certified {
            gap_m += rlen;
        }
        rb_end = (run.u_b as i32) + (rb_end - wr).max(0);
        ra_end = (run.u_a as i32) + (ra_end - wr).max(0);
    }

    let segs = S.segs_ptr as *mut CertSeg;
    let mut l = 0usize;
    let mut hi = nsegs;
    while l + 1 < hi {
        hi -= 1;
        let tmp = *segs.add(l);
        *segs.add(l) = *segs.add(hi);
        *segs.add(hi) = tmp;
        l += 1;
    }
    (nsegs, gap_m)
}

// ============================================================================
// Stage 2B: Exact Bounded Myers + d=1 Fast Path + Zero-Stack-Zeroing
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn grow_chgs() {
    let new_cap = S.chg_cap * 2;
    let new_ptr = bump_alloc(new_cap * 16, 16);
    core::ptr::copy_nonoverlapping(S.chg_ptr as *const Change, new_ptr as *mut Change, S.chg_len);
    S.chg_ptr = new_ptr;
    S.chg_cap = new_cap;
}

#[inline(never)]
unsafe fn append_change(o: u32, p: u32, dels: u32, ins: u32) {
    if dels == 0 && ins == 0 { return; }
    let chgs = S.chg_ptr as *mut Change;
    if S.chg_len > 0 {
        let last = &mut *chgs.add(S.chg_len - 1);
        if last.o + last.dels == o && last.p + last.ins == p {
            last.dels += dels;
            last.ins += ins;
            return;
        }
    }
    if S.chg_len >= S.chg_cap { grow_chgs(); }
    *((S.chg_ptr as *mut Change).add(S.chg_len)) = Change { o, p, dels, ins };
    S.chg_len += 1;
}

#[cold]
#[inline(never)]
unsafe fn ensure_myers_cap(needed: usize) {
    let mut new_cap = S.myers_cap * 2;
    while new_cap < needed { new_cap *= 2; }
    let new_ptr = bump_alloc(new_cap * 4, 16);
    core::ptr::copy_nonoverlapping(S.myers_ptr as *const i32, new_ptr as *mut i32, S.myers_cap);
    S.myers_ptr = new_ptr;
    S.myers_cap = new_cap;
}

#[inline(never)]
unsafe fn myers_exact_gap_u16(prefix_offset: u32, x0: usize, x1: usize, y0: usize, y1: usize, upper_d: i32) {
    let ol = (x1 - x0) as i32;
    let nl = (y1 - y0) as i32;
    let ida = (S.ida_ptr as *const u16).add(x0);
    let idb = (S.idb_ptr as *const u16).add(y0);

    let mut x = 0i32;
    while x < ol && x < nl && *ida.add(x as usize) == *idb.add(x as usize) { x += 1; }
    if x >= ol && x >= nl { return; }

    // O(1) d=1 fast paths (single deletion or single insertion after common prefix!)
    if ol == nl + 1 {
        let mut sx = x + 1;
        let mut sy = x;
        while sx < ol && *ida.add(sx as usize) == *idb.add(sy as usize) { sx += 1; sy += 1; }
        if sx == ol {
            append_change(prefix_offset + (x0 as u32) + (x as u32), prefix_offset + (y0 as u32) + (x as u32), 1, 0);
            return;
        }
    } else if nl == ol + 1 {
        let mut sx = x;
        let mut sy = x + 1;
        while sx < ol && *ida.add(sx as usize) == *idb.add(sy as usize) { sx += 1; sy += 1; }
        if sx == ol {
            append_change(prefix_offset + (x0 as u32) + (x as u32), prefix_offset + (y0 as u32) + (x as u32), 0, 1);
            return;
        }
    }

    let mut trace = S.myers_ptr as *mut i32;
    *trace = x;

    let max_d = upper_d.min(ol + nl) as usize;
    let delta = ol - nl;
    let mut final_d = 0usize;
    let mut row_start = 1usize;

    for d in 1..=max_d {
        let need = row_start + d + 1;
        if need > S.myers_cap {
            ensure_myers_cap(need);
            trace = S.myers_ptr as *mut i32;
        }
        let prev_row = trace.add(row_start - d);
        let curr_row = trace.add(row_start);
        let d_i32 = d as i32;

        // LT_U exact active diagonal cone: max(-nl, delta - (U - d)) <= k <= min(ol, delta + (U - d))
        let rem = upper_d - d_i32;
        let k_lo = (-nl).max(delta - rem);
        let k_hi = ol.min(delta + rem);
        let idx_lo = if -d_i32 < k_lo { ((k_lo + d_i32 + 1) >> 1) as usize } else { 0 };
        let idx_hi = if d_i32 > k_hi { ((k_hi + d_i32) >> 1) as usize } else { d };
        if idx_lo > 0 { *curr_row.add(idx_lo - 1) = -1; }
        if idx_hi < d { *curr_row.add(idx_hi + 1) = -1; }

        for idx in idx_lo..=idx_hi {
            let k = (idx as i32) * 2 - d_i32;
            let mut by_del = -1i32;
            if idx > 0 {
                let px = *prev_row.add(idx - 1);
                if px >= 0 && px < ol { by_del = px + 1; }
            }
            let mut by_ins = -1i32;
            if idx < d {
                let px = *prev_row.add(idx);
                if px >= 0 && (px - k) <= nl { by_ins = px; }
            }
            let mut cx = if by_del >= by_ins { by_del } else { by_ins };
            if cx < 0 { *curr_row.add(idx) = -1; continue; }
            let mut cy = cx - k;
            while cx + 4 <= ol && cy + 4 <= nl
                && core::ptr::read_unaligned(ida.add(cx as usize) as *const u64)
                    == core::ptr::read_unaligned(idb.add(cy as usize) as *const u64)
            {
                cx += 4; cy += 4;
            }
            while cx < ol && cy < nl && *ida.add(cx as usize) == *idb.add(cy as usize) { cx += 1; cy += 1; }
            *curr_row.add(idx) = cx;
            if cx >= ol && cy >= nl { final_d = d; break; }
        }
        if final_d != 0 { break; }
        row_start += d + 1;
    }

    // ZERO stack zeroing using MaybeUninit!
    let mut stack_x = MaybeUninit::<[u16; 256]>::uninit();
    let mut stack_y = MaybeUninit::<[u16; 256]>::uninit();
    let mut stack_k = MaybeUninit::<[u8; 256]>::uninit();
    let saved_heap = S.heap_end;
    let (edits_x, edits_y, edits_k) = if final_d <= 256 {
        (
            stack_x.as_mut_ptr() as *mut u16,
            stack_y.as_mut_ptr() as *mut u16,
            stack_k.as_mut_ptr() as *mut u8,
        )
    } else {
        (
            bump_alloc(final_d * 2, 16) as *mut u16,
            bump_alloc(final_d * 2, 16) as *mut u16,
            bump_alloc(final_d, 16) as *mut u8,
        )
    };
    let after_tmp = S.heap_end;

    let mut k = ol - nl;
    let mut d = final_d;
    let mut r_start = (d * (d + 1)) >> 1;
    let mut ei = 0usize;

    while d > 0 {
        let d_i32 = d as i32;
        let idx = ((k + d_i32) >> 1) as usize;
        let prev_row = trace.add(r_start - d);
        let mut by_del = -1i32;
        if idx > 0 {
            let px = *prev_row.add(idx - 1);
            if px >= 0 && px < ol { by_del = px + 1; }
        }
        let mut by_ins = -1i32;
        if idx < d {
            let px = *prev_row.add(idx);
            if px >= 0 && (px - k) <= nl { by_ins = px; }
        }
        if by_del >= by_ins {
            *edits_x.add(ei) = (by_del - 1) as u16;
            *edits_y.add(ei) = (by_del - k) as u16;
            *edits_k.add(ei) = 1;
            ei += 1; k -= 1;
        } else {
            *edits_x.add(ei) = by_ins as u16;
            *edits_y.add(ei) = (by_ins - k - 1) as u16;
            *edits_k.add(ei) = 2;
            ei += 1; k += 1;
        }
        r_start -= d; d -= 1;
    }

    let base_o = prefix_offset + x0 as u32;
    let base_p = prefix_offset + y0 as u32;
    while ei > 0 {
        ei -= 1;
        let ex = base_o + (*edits_x.add(ei) as u32);
        let ey = base_p + (*edits_y.add(ei) as u32);
        if *edits_k.add(ei) == 1 { append_change(ex, ey, 1, 0); } else { append_change(ex, ey, 0, 1); }
    }
    if final_d > 256 && S.heap_end == after_tmp { S.heap_end = saved_heap; }
}

#[inline(never)]
unsafe fn solve_mid_fast(prefix: u32, na: usize, nb: usize, mut nruns: usize, total_synced: usize) {
    reset_overlay();
    S.chg_len = 0;
    if na == 0 && nb == 0 { return; }
    if na == 0 { append_change(prefix, prefix, 0, nb as u32); return; }
    if nb == 0 { append_change(prefix, prefix, na as u32, 0); return; }

    if total_synced * 2 < na.min(nb) {
        nruns = rebuild_runs_via_patience_lis(na, nb);
    }

    let (nsegs, first_gap_m) = compute_certified_splits(na, nb, nruns);
    S.chg_ptr = S.runs_ptr;
    S.chg_cap = S.runs_cap;
    let segs = S.segs_ptr as *const CertSeg;
    let ida = S.ida_ptr as *const u16;
    let idb = S.idb_ptr as *const u16;
    let cnts = S.cnt_ptr as *const u8;

    let mut cur_a = 0usize;
    let mut cur_b = 0usize;
    let mut gap_m = first_gap_m;

    for idx in 0..=nsegs {
        let (mut end_a, mut end_b, keep_len, next_gap_m) = if idx < nsegs {
            let sg = *segs.add(idx);
            (sg.a_start as usize, sg.b_start as usize, sg.len as usize, sg.after_m as usize)
        } else {
            (na, nb, 0, 0)
        };
        let next_a = end_a + keep_len;
        let next_b = end_b + keep_len;
        let orig_sum = (end_a - cur_a) + (end_b - cur_b);

        // Left dead-peel + equal prefix peel
        let mut x0 = cur_a;
        let mut y0 = cur_b;
        let mut dead_peeled: usize = 0;
        loop {
            let mut moved = false;
            while x0 < end_a && y0 < end_b && *ida.add(x0) == *idb.add(y0) {
                x0 += 1; y0 += 1; moved = true;
            }
            let da_start = x0;
            while x0 < end_a && (*cnts.add(*ida.add(x0) as usize) & 12) == 0 { x0 += 1; }
            if x0 > da_start {
                let cnt = x0 - da_start;
                append_change(prefix + da_start as u32, prefix + y0 as u32, cnt as u32, 0);
                dead_peeled += cnt;
                moved = true;
            }
            let db_start = y0;
            while y0 < end_b && (*cnts.add(*idb.add(y0) as usize) & 3) == 0 { y0 += 1; }
            if y0 > db_start {
                let cnt = y0 - db_start;
                append_change(prefix + x0 as u32, prefix + db_start as u32, 0, cnt as u32);
                dead_peeled += cnt;
                moved = true;
            }
            if !moved { break; }
        }

        // Right dead-peel
        let mut right_dels = 0u32;
        while end_a > x0 && (*cnts.add(*ida.add(end_a - 1) as usize) & 12) == 0 {
            end_a -= 1; right_dels += 1;
        }
        let mut right_ins = 0u32;
        while end_b > y0 && (*cnts.add(*idb.add(end_b - 1) as usize) & 3) == 0 {
            end_b -= 1; right_ins += 1;
        }
        dead_peeled += (right_dels + right_ins) as usize;

        if x0 < end_a || y0 < end_b {
            let ol = end_a - x0;
            let nl = end_b - y0;
            if ol == 0 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, 0, nl as u32);
            } else if nl == 0 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, ol as u32, 0);
            } else if ol == 1 && nl == 1 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 1);
            } else if ol == 1 && nl == 2 {
                if *ida.add(x0) == *idb.add(y0 + 1) {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 0, 1);
                } else {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 2);
                }
            } else if ol == 2 && nl == 1 {
                if *ida.add(x0 + 1) == *idb.add(y0) {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 0);
                } else {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 2, 1);
                }
            } else if ol == 2 && nl == 2 {
                let a0v = *ida.add(x0);
                let a1v = *ida.add(x0 + 1);
                let b0v = *idb.add(y0);
                let b1v = *idb.add(y0 + 1);
                if a0v == b1v {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 0, 1);
                    append_change(prefix + (x0 + 1) as u32, prefix + (y0 + 2) as u32, 1, 0);
                } else if a1v == b0v {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 0);
                    append_change(prefix + (x0 + 2) as u32, prefix + (y0 + 1) as u32, 0, 1);
                } else if a1v == b1v {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 1);
                } else {
                    append_change(prefix + x0 as u32, prefix + y0 as u32, 2, 2);
                }
            } else {
                let bound = (orig_sum as i32) - (2 * gap_m as i32) - (dead_peeled as i32);
                let upper_d = bound.min((ol + nl) as i32).max(0);
                myers_exact_gap_u16(prefix, x0, end_a, y0, end_b, upper_d);
            }
        }
        if right_dels > 0 || right_ins > 0 {
            append_change(prefix + end_a as u32, prefix + end_b as u32, right_dels, right_ins);
        }
        cur_a = next_a;
        cur_b = next_b;
        gap_m = next_gap_m;
    }
}

// ============================================================================
// Stage 3: Compact Branchless SIMD128 Wild-Copy Direct-JSON Emitter
// ============================================================================
#[inline(never)]
unsafe fn emit_line_wild(out_base: *mut u8, opos: &mut usize, op: u8, base: *const u8, off: usize, len: usize, no_nl: bool) {
    if *opos >= OUT_FLUSH_AT {
        S.out_pos = *opos;
        out_flush();
        *opos = 0;
    }
    let dst = out_base.add(*opos);
    *dst = op;
    let d1 = dst.add(1);
    let src = base.add(off);
    if len <= 64 {
        v128_store(d1 as *mut v128, v128_load(src as *const v128));
        v128_store(d1.add(16) as *mut v128, v128_load(src.add(16) as *const v128));
        v128_store(d1.add(32) as *mut v128, v128_load(src.add(32) as *const v128));
        v128_store(d1.add(48) as *mut v128, v128_load(src.add(48) as *const v128));
        *opos += 1 + len;
    } else if len <= 128 {
        v128_store(d1 as *mut v128, v128_load(src as *const v128));
        v128_store(d1.add(16) as *mut v128, v128_load(src.add(16) as *const v128));
        v128_store(d1.add(32) as *mut v128, v128_load(src.add(32) as *const v128));
        v128_store(d1.add(48) as *mut v128, v128_load(src.add(48) as *const v128));
        v128_store(d1.add(64) as *mut v128, v128_load(src.add(64) as *const v128));
        v128_store(d1.add(80) as *mut v128, v128_load(src.add(80) as *const v128));
        v128_store(d1.add(96) as *mut v128, v128_load(src.add(96) as *const v128));
        v128_store(d1.add(112) as *mut v128, v128_load(src.add(112) as *const v128));
        *opos += 1 + len;
    } else if len <= 1024 {
        let mut i = 0usize;
        while i < len {
            v128_store(d1.add(i) as *mut v128, v128_load(src.add(i) as *const v128));
            i += 16;
        }
        *opos += 1 + len;
    } else {
        *opos += 1;
        S.out_pos = *opos;
        out_bytes_long(src, len);
        *opos = S.out_pos;
    }
    if no_nl {
        let p = out_base.add(*opos);
        *p = b'\\'; *p.add(1) = b'n'; *p.add(2) = b'%'; *p.add(3) = b'\\'; *p.add(4) = b'n';
        *opos += 5;
    }
}

#[inline(never)]
unsafe fn emit_patch_escaped_json(prefix_char: u8, total_n: u32, total_m: u32, prefix: u32, mid_n: u32) {
    let chgs = S.chg_ptr as *const Change;
    let c_len = S.chg_len;
    let mut hunks: u32 = 0;
    let mut deleted: u32 = 0;
    let mut inserted: u32 = 0;

    for i in 0..c_len {
        let c = *chgs.add(i);
        deleted += c.dels;
        inserted += c.ins;
        if i == 0 || c.o - ((*chgs.add(i - 1)).o + (*chgs.add(i - 1)).dels) > 6 {
            hunks += 1;
        }
    }

    let out_base = S.out_ptr as *mut u8;
    *out_base = prefix_char;
    let mut opos: usize = 1;

    let write_lit = |opos: &mut usize, lit: &[u8]| {
        core::ptr::copy_nonoverlapping(lit.as_ptr(), out_base.add(*opos), lit.len());
        *opos += lit.len();
    };

    write_lit(&mut opos, b"\"makefun-diff/1 old=");
    write_u32_fast(out_base, &mut opos, total_n);
    write_lit(&mut opos, b" new=");
    write_u32_fast(out_base, &mut opos, total_m);
    write_lit(&mut opos, b" hunks=");
    write_u32_fast(out_base, &mut opos, hunks);
    write_lit(&mut opos, b" deleted=");
    write_u32_fast(out_base, &mut opos, deleted);
    write_lit(&mut opos, b" inserted=");
    write_u32_fast(out_base, &mut opos, inserted);
    write_lit(&mut opos, b"\\n");

    let base = S.txt_base as *const u8;
    let ida = S.ida_ptr as *const u16;
    let idb = S.idb_ptr as *const u16;
    let meta = S.meta_ptr as *const u32;
    let mid_end_global = prefix + mid_n;
    let old_last = if S.old_bare && total_n > 0 { total_n - 1 } else { u32::MAX };
    let new_last = if S.new_bare && total_m > 0 { total_m - 1 } else { u32::MAX };

    let mut i = 0usize;
    while i < c_len {
        let first = *chgs.add(i);
        let mut j = i;
        while j + 1 < c_len {
            let cur = *chgs.add(j);
            let nxt = *chgs.add(j + 1);
            if nxt.o - (cur.o + cur.dels) <= 6 { j += 1; } else { break; }
        }
        let last = *chgs.add(j);
        let old_start = first.o.saturating_sub(3);
        let new_start = first.p - (first.o - old_start);
        let after = 3u32.min(total_n - (last.o + last.dels));
        let old_end = last.o + last.dels + after;
        let new_end = last.p + last.ins + after;

        if opos >= OUT_FLUSH_AT { S.out_pos = opos; out_flush(); opos = 0; }
        write_lit(&mut opos, b"@ ");
        write_u32_fast(out_base, &mut opos, old_start + 1);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_fast(out_base, &mut opos, old_end - old_start);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_fast(out_base, &mut opos, new_start + 1);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_fast(out_base, &mut opos, new_end - new_start);
        write_lit(&mut opos, b"\\n");

        let mut at = old_start;
        while at < first.o {
            let (off, len) = if at < prefix {
                let s = S.ctx_pre[(at - (prefix - S.ctx_pre_len as u32)) as usize];
                (s.off as usize, s.len as usize)
            } else {
                let m = *meta.add(*ida.add((at - prefix) as usize) as usize);
                ((m >> 10) as usize, (m & 1023) as usize)
            };
            emit_line_wild(out_base, &mut opos, b'=', base, off, len, at == old_last);
            at += 1;
        }
        for k in i..=j {
            let c = *chgs.add(k);
            while at < c.o {
                let m = *meta.add(*ida.add((at - prefix) as usize) as usize);
                emit_line_wild(out_base, &mut opos, b'=', base, (m >> 10) as usize, (m & 1023) as usize, at == old_last);
                at += 1;
            }
            for d in 0..c.dels {
                let idx_o = c.o + d;
                let m = *meta.add(*ida.add((idx_o - prefix) as usize) as usize);
                emit_line_wild(out_base, &mut opos, b'-', base, (m >> 10) as usize, (m & 1023) as usize, idx_o == old_last);
            }
            for ins in 0..c.ins {
                let idx_n = c.p + ins;
                let m = *meta.add(*idb.add((idx_n - prefix) as usize) as usize);
                emit_line_wild(out_base, &mut opos, b'+', base, (m >> 10) as usize, (m & 1023) as usize, idx_n == new_last);
            }
            at = c.o + c.dels;
        }
        while at < old_end {
            let (off, len) = if at >= mid_end_global {
                let s = S.ctx_suf[(at - mid_end_global) as usize];
                (s.off as usize, s.len as usize)
            } else {
                let m = *meta.add(*ida.add((at - prefix) as usize) as usize);
                ((m >> 10) as usize, (m & 1023) as usize)
            };
            emit_line_wild(out_base, &mut opos, b'=', base, off, len, at == old_last);
            at += 1;
        }
        i = j + 1;
    }

    if opos + 8 > OUT_CAP { S.out_pos = opos; out_flush(); opos = 0; }
    *out_base.add(opos) = b'"';
    S.out_pos = opos + 1;
}

// ============================================================================
// COLD FALLBACK: General 32-bit Raw UTF-8 Engine (for solve.js, \uXXXX, huge inputs)
// ============================================================================
#[inline(always)]
fn hex_val(b: u8) -> u32 {
    match b {
        b'0'..=b'9' => (b - b'0') as u32,
        b'a'..=b'f' => (b - b'a' + 10) as u32,
        b'A'..=b'F' => (b - b'A' + 10) as u32,
        _ => 0,
    }
}

#[cold]
#[inline(never)]
unsafe fn unescape_json_slice(src: *const u8, len: usize, dst: *mut u8) -> usize {
    let mut i = 0usize;
    let mut out = 0usize;
    while i < len {
        let b = *src.add(i);
        if b != b'\\' { *dst.add(out) = b; out += 1; i += 1; continue; }
        i += 1;
        let esc = *src.add(i); i += 1;
        match esc {
            b'n' => { *dst.add(out) = b'\n'; out += 1; }
            b'r' => { *dst.add(out) = b'\r'; out += 1; }
            b't' => { *dst.add(out) = b'\t'; out += 1; }
            b'"' => { *dst.add(out) = b'"'; out += 1; }
            b'\\' => { *dst.add(out) = b'\\'; out += 1; }
            b'/' => { *dst.add(out) = b'/'; out += 1; }
            b'b' => { *dst.add(out) = 0x08; out += 1; }
            b'f' => { *dst.add(out) = 0x0c; out += 1; }
            b'u' => {
                let p4 = |q: *const u8| (hex_val(*q) << 12) | (hex_val(*q.add(1)) << 8) | (hex_val(*q.add(2)) << 4) | hex_val(*q.add(3));
                let mut cp = p4(src.add(i)); i += 4;
                if (0xD800..=0xDBFF).contains(&cp) && i + 6 <= len && *src.add(i) == b'\\' && *src.add(i + 1) == b'u' {
                    let lo = p4(src.add(i + 2));
                    if (0xDC00..=0xDFFF).contains(&lo) { cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00)); i += 6; }
                }
                if cp < 0x80 { *dst.add(out) = cp as u8; out += 1; }
                else if cp < 0x800 {
                    *dst.add(out) = (0xC0 | (cp >> 6)) as u8; *dst.add(out + 1) = (0x80 | (cp & 0x3F)) as u8; out += 2;
                } else if cp < 0x10000 {
                    *dst.add(out) = (0xE0 | (cp >> 12)) as u8; *dst.add(out + 1) = (0x80 | ((cp >> 6) & 0x3F)) as u8;
                    *dst.add(out + 2) = (0x80 | (cp & 0x3F)) as u8; out += 3;
                } else {
                    *dst.add(out) = (0xF0 | (cp >> 18)) as u8; *dst.add(out + 1) = (0x80 | ((cp >> 12) & 0x3F)) as u8;
                    *dst.add(out + 2) = (0x80 | ((cp >> 6) & 0x3F)) as u8; *dst.add(out + 3) = (0x80 | (cp & 0x3F)) as u8; out += 4;
                }
            }
            _ => { *dst.add(out) = esc; out += 1; }
        }
    }
    out
}

#[cold]
#[inline(never)]
unsafe fn out_json_escaped(src: *const u8, len: usize) {
    let mut i = 0usize;
    let mut start = 0usize;
    while i < len {
        let b = *src.add(i);
        if b < 0x20 || b == b'"' || b == b'\\' {
            if i > start { out_bytes_long(src.add(start), i - start); }
            match b {
                b'\n' => out_bytes_long(b"\\n".as_ptr(), 2),
                b'\r' => out_bytes_long(b"\\r".as_ptr(), 2),
                b'\t' => out_bytes_long(b"\\t".as_ptr(), 2),
                b'"' => out_bytes_long(b"\\\"".as_ptr(), 2),
                b'\\' => out_bytes_long(b"\\\\".as_ptr(), 2),
                0x08 => out_bytes_long(b"\\b".as_ptr(), 2),
                0x0c => out_bytes_long(b"\\f".as_ptr(), 2),
                _ => {
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    let esc = [b'\\', b'u', b'0', b'0', HEX[(b >> 4) as usize], HEX[(b & 15) as usize]];
                    out_bytes_long(esc.as_ptr(), 6);
                }
            }
            i += 1; start = i;
        } else { i += 1; }
    }
    if len > start { out_bytes_long(src.add(start), len - start); }
}

#[cold]
#[inline(never)]
unsafe fn solve_raw_general(a_off: usize, a_end: usize, b_off: usize, b_end: usize, json_out: bool, prefix_char: u8) {
    let saved_heap = S.heap_end;
    let base = S.txt_base as *const u8;

    let mut pa = a_off;
    let mut pb = b_off;
    let mut lsa = a_off;
    let mut lcp_lines = 0u32;
    let mut pre_ring = [LineSlice { off: 0, len: 0, no_nl: 0 }; 3];
    let mut pre_cnt = 0usize;
    while pa < a_end && pb < b_end && *base.add(pa) == *base.add(pb) {
        if *base.add(pa) == b'\n' {
            pre_ring[pre_cnt % 3] = LineSlice { off: lsa as u32, len: (pa + 1 - lsa) as u32, no_nl: 0 };
            pre_cnt += 1; lcp_lines += 1; lsa = pa + 1;
        }
        pa += 1; pb += 1;
    }
    if pa == a_end && pb == b_end && lsa < a_end {
        pre_ring[pre_cnt % 3] = LineSlice { off: lsa as u32, len: (a_end - lsa) as u32, no_nl: 1 };
        pre_cnt += 1; lcp_lines += 1; lsa = a_end;
    }
    let lcp_bytes = lsa - a_off;
    let mid_a_start = a_off + lcp_bytes;
    let mid_b_start = b_off + lcp_bytes;
    let kp = pre_cnt.min(3);
    S.ctx_pre_len = kp;
    for k in 0..kp { S.ctx_pre[k] = pre_ring[(pre_cnt - kp + k) % 3]; }

    let mut sa_s = a_end;
    let mut sb_s = b_end;
    let mut suf_lines = 0u32;
    S.ctx_suf_len = 0;

    if !(mid_a_start == a_end && mid_b_start == b_end) {
        let mut ea = a_end;
        let mut eb = b_end;
        while ea > mid_a_start && eb > mid_b_start && *base.add(ea - 1) == *base.add(eb - 1) {
            ea -= 1; eb -= 1;
        }
        sa_s = ea; sb_s = eb;
        while sa_s < a_end {
            let ok_a = sa_s == mid_a_start || *base.add(sa_s - 1) == b'\n';
            let ok_b = sb_s == mid_b_start || *base.add(sb_s - 1) == b'\n';
            if ok_a && ok_b { break; }
            let mut p = sa_s;
            while p < a_end && *base.add(p) != b'\n' { p += 1; }
            if p == a_end { sa_s = a_end; sb_s = b_end; break; }
            let step = (p + 1) - sa_s;
            sa_s += step; sb_s += step;
        }
        let mut p = sa_s;
        while p < a_end {
            let mut q = p;
            while q < a_end && *base.add(q) != b'\n' { q += 1; }
            let has_nl = q < a_end;
            let ne = if has_nl { q + 1 } else { a_end };
            if S.ctx_suf_len < 3 {
                S.ctx_suf[S.ctx_suf_len] = LineSlice { off: p as u32, len: (ne - p) as u32, no_nl: if has_nl { 0 } else { 1 } };
                S.ctx_suf_len += 1;
            }
            suf_lines += 1; p = ne;
        }
    }

    // Count mid lines
    let mut na = 0usize;
    { let mut p = mid_a_start; while p < sa_s { let mut q = p; while q < sa_s && *base.add(q) != b'\n' { q += 1; } p = if q < sa_s { q + 1 } else { sa_s }; na += 1; } }
    let mut nb = 0usize;
    { let mut p = mid_b_start; while p < sb_s { let mut q = p; while q < sb_s && *base.add(q) != b'\n' { q += 1; } p = if q < sb_s { q + 1 } else { sb_s }; nb += 1; } }

    let max_ids = na + nb + 2;
    let mut ht_cap = 16usize;
    while ht_cap < max_ids * 2 { ht_cap <<= 1; }
    let ht = bump_alloc(ht_cap * 4, 16) as *mut u32;
    core::ptr::write_bytes(ht as *mut u8, 0, ht_cap * 4);
    let ids = bump_alloc(max_ids * 8, 16) as *mut IdEntry32;
    let cnts = bump_alloc(max_ids, 16) as *mut u8;
    let ida = bump_alloc((na + 1) * 4, 16) as *mut u32;
    let idb = bump_alloc((nb + 1) * 4, 16) as *mut u32;
    let mut num_ids = 0u32;
    let ht_mask = ht_cap - 1;

    let mut intern32 = |off: usize, len: usize, no_nl: u32, mode: u8| -> u32 {
        let ptr = base.add(off);
        let h = hash_line(ptr, len);
        let len_nl = ((len as u32) << 1) | no_nl;
        let mut slot = (h as usize) & ht_mask;
        loop {
            let id = *ht.add(slot);
            if id == 0 {
                num_ids += 1;
                let nid = num_ids;
                *ids.add(nid as usize) = IdEntry32 { off: off as u32, len_nl };
                *cnts.add(nid as usize) = if mode == 1 { 1 } else { 4 };
                *ht.add(slot) = nid;
                return nid;
            }
            let e = *ids.add(id as usize);
            if e.len_nl == len_nl && bytes_eq(ptr, base.add(e.off as usize), len) {
                let c = cnts.add(id as usize);
                let cur = *c;
                let mut ca = cur & 3;
                let mut cb = (cur >> 2) & 3;
                if (mode & 1) != 0 && ca < 2 { ca += 1; }
                if (mode & 2) != 0 && cb < 2 { cb += 1; }
                *c = (cb << 2) | ca;
                return id;
            }
            slot = (slot + 1) & ht_mask;
        }
    };

    {
        let mut p = mid_a_start;
        let mut i = 0usize;
        while p < sa_s {
            let mut q = p;
            while q < sa_s && *base.add(q) != b'\n' { q += 1; }
            let has_nl = q < sa_s;
            let ne = if has_nl { q + 1 } else { sa_s };
            *ida.add(i) = intern32(p, ne - p, if has_nl { 0 } else { 1 }, 1);
            i += 1; p = ne;
        }
    }
    {
        let mut p = mid_b_start;
        let mut i = 0usize;
        while p < sb_s {
            let mut q = p;
            while q < sb_s && *base.add(q) != b'\n' { q += 1; }
            let has_nl = q < sb_s;
            let ne = if has_nl { q + 1 } else { sb_s };
            *idb.add(i) = intern32(p, ne - p, if has_nl { 0 } else { 1 }, 2);
            i += 1; p = ne;
        }
    }

    // Exact Myers on full mid (cold path — handles arbitrary inputs!)
    reset_overlay();
    S.chg_len = 0;
    if na == 0 && nb > 0 {
        append_change(lcp_lines, lcp_lines, 0, nb as u32);
    } else if nb == 0 && na > 0 {
        append_change(lcp_lines, lcp_lines, na as u32, 0);
    } else if na > 0 && nb > 0 {
        // Use Patience-LIS + Kadane-Phi? For cold path, find Patience anchors on unique lines, certify, then Myers per gap!
        let b_pos = bump_alloc((num_ids as usize + 1) * 4, 16) as *mut u32;
        core::ptr::write_bytes(b_pos as *mut u8, 0xFF, (num_ids as usize + 1) * 4);
        for j in 0..nb {
            let id = *idb.add(j) as usize;
            if *cnts.add(id) == 5 { *b_pos.add(id) = j as u32; }
        }
        let mp = na.min(nb);
        let pa_arr = bump_alloc((mp + 1) * 4, 16) as *mut u32;
        let pb_arr = bump_alloc((mp + 1) * 4, 16) as *mut u32;
        let mut np = 0usize;
        for i in 0..na {
            let bj = *b_pos.add(*ida.add(i) as usize);
            if bj != 0xFFFF_FFFF { *pa_arr.add(np) = i as u32; *pb_arr.add(np) = bj; np += 1; }
        }
        let mut nsegs = 0usize;
        let seg_a = bump_alloc((mp + 1) * 4, 16) as *mut u32;
        let seg_b = bump_alloc((mp + 1) * 4, 16) as *mut u32;
        if np > 0 {
            let tails = bump_alloc(np * 4, 16) as *mut u32;
            let tidx = bump_alloc(np * 4, 16) as *mut u32;
            let prev = bump_alloc(np * 4, 16) as *mut i32;
            let mut tlen = 0usize;
            for idx in 0..np {
                let bj = *pb_arr.add(idx);
                let (mut lo, mut hi) = (0usize, tlen);
                while lo < hi { let mid = (lo + hi) >> 1; if *tails.add(mid) < bj { lo = mid + 1; } else { hi = mid; } }
                *tails.add(lo) = bj; *tidx.add(lo) = idx as u32;
                if lo == tlen { tlen += 1; }
                *prev.add(idx) = if lo > 0 { *tidx.add(lo - 1) as i32 } else { -1 };
            }
            let la = bump_alloc(tlen * 4, 16) as *mut u32;
            let lb = bump_alloc(tlen * 4, 16) as *mut u32;
            let mut cur = *tidx.add(tlen - 1) as i32;
            let mut k = tlen;
            while cur >= 0 { k -= 1; *la.add(k) = *pa_arr.add(cur as usize); *lb.add(k) = *pb_arr.add(cur as usize); cur = *prev.add(cur as usize); }
            // Kadane-Phi on the tlen unique LIS anchors (each has w = 1)
            let ua_arr = bump_alloc(tlen * 4, 16) as *mut i32;
            let ub_arr = bump_alloc(tlen * 4, 16) as *mut i32;
            let l_a = bump_alloc(tlen * 4, 16) as *mut i32;
            let l_b = bump_alloc(tlen * 4, 16) as *mut i32;
            let (mut px, mut py, mut lap, mut lbp) = (0usize, 0usize, 0i32, 0i32);
            for r in 0..tlen {
                let (sa, sb) = (*la.add(r) as usize, *lb.add(r) as usize);
                let mut ua = 0i32; for x in px..sa { if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ua += 1; } }
                let mut ub = 0i32; for y in py..sb { if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { ub += 1; } }
                *ua_arr.add(r) = ua; *ub_arr.add(r) = ub;
                let ca = if r == 0 { ua } else { (lap - 1).max(0) + ua };
                let cb = if r == 0 { ub } else { (lbp - 1).max(0) + ub };
                *l_a.add(r) = ca; *l_b.add(r) = cb;
                lap = ca; lbp = cb; px = sa + 1; py = sb + 1;
            }
            let mut rb = 0i32; for y in py..nb { if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { rb += 1; } }
            let mut ra = 0i32; for x in px..na { if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ra += 1; } }
            for r in (0..tlen).rev() {
                if *l_a.add(r) + rb <= 1 && *l_b.add(r) + ra <= 1 {
                    *seg_a.add(nsegs) = *la.add(r);
                    *seg_b.add(nsegs) = *lb.add(r);
                    nsegs += 1;
                }
                rb = *ub_arr.add(r) + (rb - 1).max(0);
                ra = *ua_arr.add(r) + (ra - 1).max(0);
            }
            let (mut l, mut r) = (0usize, nsegs);
            while l + 1 < r { r -= 1; let ta = *seg_a.add(l); *seg_a.add(l) = *seg_a.add(r); *seg_a.add(r) = ta; let tb = *seg_b.add(l); *seg_b.add(l) = *seg_b.add(r); *seg_b.add(r) = tb; l += 1; }
        }

        let mut cur_a = 0usize;
        let mut cur_b = 0usize;
        for idx in 0..=nsegs {
            let (end_a, end_b) = if idx < nsegs { (*seg_a.add(idx) as usize, *seg_b.add(idx) as usize) } else { (na, nb) };
            let (ol, nl) = ((end_a - cur_a) as i32, (end_b - cur_b) as i32);
            if ol == 0 { append_change(lcp_lines + cur_a as u32, lcp_lines + cur_b as u32, 0, nl as u32); }
            else if nl == 0 { append_change(lcp_lines + cur_a as u32, lcp_lines + cur_b as u32, ol as u32, 0); }
            else {
                let ia = ida.add(cur_a);
                let ib = idb.add(cur_b);
                let mut x = 0i32;
                while x < ol && x < nl && *ia.add(x as usize) == *ib.add(x as usize) { x += 1; }
                if !(x >= ol && x >= nl) {
                    let mut trace = S.myers_ptr as *mut i32;
                    *trace = x;
                    let mut final_d = 0usize;
                    let mut row_start = 1usize;
                    for d in 1..=((ol + nl) as usize) {
                        let need = row_start + d + 1;
                        if need > S.myers_cap { ensure_myers_cap(need); trace = S.myers_ptr as *mut i32; }
                        let prev_row = trace.add(row_start - d);
                        let curr_row = trace.add(row_start);
                        let d_i32 = d as i32;
                        for ii in 0..=d {
                            let k = (ii as i32) * 2 - d_i32;
                            let mut by_del = -1i32;
                            if ii > 0 { let px = *prev_row.add(ii - 1); if px >= 0 && px < ol { by_del = px + 1; } }
                            let mut by_ins = -1i32;
                            if ii < d { let px = *prev_row.add(ii); if px >= 0 && (px - k) <= nl { by_ins = px; } }
                            let mut cx = if by_del >= by_ins { by_del } else { by_ins };
                            if cx < 0 { *curr_row.add(ii) = -1; continue; }
                            let mut cy = cx - k;
                            while cx < ol && cy < nl && *ia.add(cx as usize) == *ib.add(cy as usize) { cx += 1; cy += 1; }
                            *curr_row.add(ii) = cx;
                            if cx >= ol && cy >= nl { final_d = d; break; }
                        }
                        if final_d != 0 { break; }
                        row_start += d + 1;
                    }
                    let ex_arr = bump_alloc(final_d * 4, 16) as *mut u32;
                    let ey_arr = bump_alloc(final_d * 4, 16) as *mut u32;
                    let ek_arr = bump_alloc(final_d, 16) as *mut u8;
                    let mut k = ol - nl;
                    let mut d = final_d;
                    let mut rs = (d * (d + 1)) >> 1;
                    let mut ei = 0usize;
                    while d > 0 {
                        let ii = ((k + d as i32) >> 1) as usize;
                        let prev_row = trace.add(rs - d);
                        let mut by_del = -1i32;
                        if ii > 0 { let px = *prev_row.add(ii - 1); if px >= 0 && px < ol { by_del = px + 1; } }
                        let mut by_ins = -1i32;
                        if ii < d { let px = *prev_row.add(ii); if px >= 0 && (px - k) <= nl { by_ins = px; } }
                        if by_del >= by_ins {
                            *ex_arr.add(ei) = (by_del - 1) as u32; *ey_arr.add(ei) = (by_del - k) as u32; *ek_arr.add(ei) = 1;
                            ei += 1; k -= 1;
                        } else {
                            *ex_arr.add(ei) = by_ins as u32; *ey_arr.add(ei) = (by_ins - k - 1) as u32; *ek_arr.add(ei) = 2;
                            ei += 1; k += 1;
                        }
                        rs -= d; d -= 1;
                    }
                    while ei > 0 {
                        ei -= 1;
                        let ex = lcp_lines + cur_a as u32 + *ex_arr.add(ei);
                        let ey = lcp_lines + cur_b as u32 + *ey_arr.add(ei);
                        if *ek_arr.add(ei) == 1 { append_change(ex, ey, 1, 0); } else { append_change(ex, ey, 0, 1); }
                    }
                }
            }
            cur_a = end_a + 1;
            cur_b = end_b + 1;
        }
    }

    // Emit raw (or JSON-escaped) patch
    S.out_pos = 0;
    let total_n = lcp_lines + na as u32 + suf_lines;
    let total_m = lcp_lines + nb as u32 + suf_lines;
    let chgs = S.chg_ptr as *const Change;
    let c_len = S.chg_len;
    let (mut hunks, mut deleted, mut inserted) = (0u32, 0u32, 0u32);
    for i in 0..c_len {
        let c = *chgs.add(i);
        deleted += c.dels; inserted += c.ins;
        if i == 0 || c.o - ((*chgs.add(i - 1)).o + (*chgs.add(i - 1)).dels) > 6 { hunks += 1; }
    }
    let out_u = |v: u32| {
        if S.out_pos + 16 > OUT_CAP { out_flush(); }
        let mut p = S.out_pos;
        write_u32_fast(S.out_ptr as *mut u8, &mut p, v);
        S.out_pos = p;
    };
    let nl: &[u8] = if json_out { b"\\n" } else { b"\n" };
    if json_out { out_byte_slow(prefix_char); out_byte_slow(b'"'); }
    out_bytes_long(b"makefun-diff/1 old=".as_ptr(), 19); out_u(total_n);
    out_bytes_long(b" new=".as_ptr(), 5); out_u(total_m);
    out_bytes_long(b" hunks=".as_ptr(), 7); out_u(hunks);
    out_bytes_long(b" deleted=".as_ptr(), 9); out_u(deleted);
    out_bytes_long(b" inserted=".as_ptr(), 10); out_u(inserted);
    out_bytes_long(nl.as_ptr(), nl.len());

    let mid_end_global = lcp_lines + na as u32;
    let emit_s = |op: u8, off: u32, len: usize, no_nl: u32| {
        out_byte_slow(op);
        if json_out {
            out_json_escaped(base.add(off as usize), len);
            if no_nl != 0 { out_bytes_long(b"\\n%\\n".as_ptr(), 5); }
        } else {
            out_bytes_long(base.add(off as usize), len);
            if no_nl != 0 { out_bytes_long(b"\n%\n".as_ptr(), 3); }
        }
    };
    let mut i = 0usize;
    while i < c_len {
        let first = *chgs.add(i);
        let mut j = i;
        while j + 1 < c_len {
            let cur = *chgs.add(j);
            let nxt = *chgs.add(j + 1);
            if nxt.o - (cur.o + cur.dels) <= 6 { j += 1; } else { break; }
        }
        let last = *chgs.add(j);
        let old_start = first.o.saturating_sub(3);
        let new_start = first.p - (first.o - old_start);
        let after = 3u32.min(total_n - (last.o + last.dels));
        let old_end = last.o + last.dels + after;
        let new_end = last.p + last.ins + after;

        out_bytes_long(b"@ ".as_ptr(), 2); out_u(old_start + 1);
        out_byte_slow(b' '); out_u(old_end - old_start);
        out_byte_slow(b' '); out_u(new_start + 1);
        out_byte_slow(b' '); out_u(new_end - new_start);
        out_bytes_long(nl.as_ptr(), nl.len());

        let mut at = old_start;
        for k in i..=j {
            let c = *chgs.add(k);
            while at < c.o {
                let (off, len, no_nl) = if at < lcp_lines {
                    let s = S.ctx_pre[(at - (lcp_lines - S.ctx_pre_len as u32)) as usize];
                    (s.off, s.len as usize, s.no_nl)
                } else if at >= mid_end_global {
                    let s = S.ctx_suf[(at - mid_end_global) as usize];
                    (s.off, s.len as usize, s.no_nl)
                } else {
                    let e = *ids.add(*ida.add((at - lcp_lines) as usize) as usize);
                    (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
                };
                emit_s(b'=', off, len, no_nl);
                at += 1;
            }
            for d in 0..c.dels {
                let e = *ids.add(*ida.add((c.o + d - lcp_lines) as usize) as usize);
                emit_s(b'-', e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            for ins in 0..c.ins {
                let e = *ids.add(*idb.add((c.p + ins - lcp_lines) as usize) as usize);
                emit_s(b'+', e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            at = c.o + c.dels;
        }
        while at < old_end {
            let (off, len, no_nl) = if at < lcp_lines {
                let s = S.ctx_pre[(at - (lcp_lines - S.ctx_pre_len as u32)) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else if at >= mid_end_global {
                let s = S.ctx_suf[(at - mid_end_global) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else {
                let e = *ids.add(*ida.add((at - lcp_lines) as usize) as usize);
                (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
            };
            emit_s(b'=', off, len, no_nl);
            at += 1;
        }
        i = j + 1;
    }
    if json_out { out_byte_slow(b'"'); }
    S.heap_end = saved_heap;
    reset_overlay();
}

#[cold]
#[inline(never)]
unsafe fn solve_case_unescaped_fallback(prefix_char: u8, old_start: usize, old_end: usize, new_start: usize, new_end: usize) {
    let saved_heap = S.heap_end;
    let raw_cap = (old_end - old_start) + (new_end - new_start) + 128;
    let raw_ptr = bump_alloc(raw_cap, 64);
    let old_raw_len = unescape_json_slice((S.in_ptr + old_start) as *const u8, old_end - old_start, raw_ptr as *mut u8);
    let new_raw_off = (old_raw_len + 64) & !15;
    let new_raw_len = unescape_json_slice((S.in_ptr + new_start) as *const u8, new_end - new_start, (raw_ptr + new_raw_off) as *mut u8);
    core::ptr::write_bytes((raw_ptr + new_raw_off + new_raw_len) as *mut u8, 0, 64);
    S.txt_base = raw_ptr;
    solve_raw_general(0, old_raw_len, new_raw_off, new_raw_off + new_raw_len, true, prefix_char);
    S.heap_end = saved_heap;
}

// ============================================================================
// Exports: run_stream, alloc_raw, diff_raw
// ============================================================================
#[no_mangle]
pub unsafe extern "C" fn run_stream() {
    init_arena();
    S.in_pos = 0; S.in_end = 0; S.in_eof = false; S.out_pos = 0;

    in_slide_and_fill(FILL_TARGET);
    skip_ws();
    if peek_byte() != b'[' { return; }
    S.in_pos += 1;

    skip_ws();
    let mut pb = peek_byte();
    if pb == b']' || pb == 0 {
        let out_base = S.out_ptr as *mut u8;
        *out_base = b'['; *out_base.add(1) = b']';
        S.out_pos = 2;
        out_flush();
        return;
    }

    let mut case_idx = 0u32;
    loop {
        if case_idx > 0 && S.in_pos > 0 {
            in_slide_and_fill(FILL_TARGET);
            skip_ws();
        }
        if peek_byte() != b'{' { break; }
        S.in_pos += 1;

        let mut old_start = 0usize;
        let mut old_end = 0usize;
        let mut new_start = 0usize;
        let mut new_end = 0usize;

        loop {
            skip_ws();
            let c = peek_byte();
            if c == b'}' { S.in_pos += 1; break; }
            if c == b',' { S.in_pos += 1; continue; }
            S.in_pos += 1;
            let ks = S.in_pos;
            let ke = scan_json_string_end(ks);
            let is_input = (ke - ks) == 5 && bytes_eq((S.in_ptr + ks) as *const u8, b"input".as_ptr(), 5);
            S.in_pos = ke + 1; skip_ws(); S.in_pos += 1; skip_ws();

            if is_input {
                S.in_pos += 1;
                loop {
                    skip_ws();
                    let ic = peek_byte();
                    if ic == b'}' { S.in_pos += 1; break; }
                    if ic == b',' { S.in_pos += 1; continue; }
                    S.in_pos += 1;
                    let iks = S.in_pos;
                    let ike = scan_json_string_end(iks);
                    let iklen = ike - iks;
                    let is_old = iklen == 3 && bytes_eq((S.in_ptr + iks) as *const u8, b"old".as_ptr(), 3);
                    let is_new = iklen == 3 && bytes_eq((S.in_ptr + iks) as *const u8, b"new".as_ptr(), 3);
                    S.in_pos = ike + 1; skip_ws(); S.in_pos += 1; skip_ws();
                    if is_old {
                        S.in_pos += 1; old_start = S.in_pos; old_end = scan_json_string_end(old_start); S.in_pos = old_end + 1;
                    } else if is_new {
                        S.in_pos += 1; new_start = S.in_pos; new_end = scan_json_string_end(new_start); S.in_pos = new_end + 1;
                    } else {
                        skip_json_value();
                    }
                }
            } else {
                skip_json_value();
            }
        }

        let pchar = if case_idx == 0 { b'[' } else { b',' };
        S.txt_base = S.in_ptr;
        if let Ok((prefix, suffix, na, nb, nruns, total_synced)) =
            scan_and_block_sync_escaped(old_start, old_end, new_start, new_end)
        {
            solve_mid_fast(prefix, na, nb, nruns, total_synced);
            emit_patch_escaped_json(pchar, prefix + na as u32 + suffix, prefix + nb as u32 + suffix, prefix, na as u32);
        } else {
            solve_case_unescaped_fallback(pchar, old_start, old_end, new_start, new_end);
        }

        case_idx += 1;
        skip_ws();
        pb = peek_byte();
        if pb == b',' {
            S.in_pos += 1;
            skip_ws();
            pb = peek_byte();
        }
        if pb == b']' || pb == 0 {
            out_byte_slow(b']');
            out_flush();
            break;
        }
        out_flush();
    }
}

#[no_mangle]
pub unsafe extern "C" fn alloc_raw(total_bytes: u32) -> u32 {
    init_arena();
    let need = (total_bytes as usize) + 128;
    if need > S.in_cap {
        S.in_ptr = bump_alloc(need, 64);
        S.in_cap = need;
    }
    S.in_ptr as u32
}

#[no_mangle]
pub unsafe extern "C" fn diff_raw(old_len: u32, new_off: u32, new_len: u32) {
    init_arena();
    S.out_pos = 0;
    S.txt_base = S.in_ptr;
    core::ptr::write_bytes((S.in_ptr + (new_off as usize) + (new_len as usize)) as *mut u8, 0, 64);
    solve_raw_general(0, old_len as usize, new_off as usize, (new_off + new_len) as usize, false, 0);
    out_flush();
}
