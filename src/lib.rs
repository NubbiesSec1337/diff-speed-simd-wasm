#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::arch::wasm32::*;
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
// Compact ~4.1 MiB L2-hot memory layout (grows dynamically for arbitrary sizes)
// ============================================================================
const OUT_CAP: usize = 256 * 1024;
const OUT_FLUSH_AT: usize = 240 * 1024;
const HT_CAP_DEFAULT: usize = 65536; // 256 KiB tagged u32 (L2-hot!)

const INIT_IN_CAP: usize = 3200 * 1024; // 3.125 MiB (zero in_grow on all 4 cases!)
const INIT_ID_CAP: usize = 45056;
const INIT_LINE_CAP: usize = 45056;
const INIT_RUN_CAP: usize = 4096;
const INIT_CHG_CAP: usize = 8192;
const INIT_MYERS_CAP: usize = 32768;

#[repr(C)]
#[derive(Copy, Clone)]
struct IdEntry {
    off: u32,
    len_nl: u32, // (len << 1) | no_nl
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MatchRun {
    a_start: u32,
    b_start: u32,
    len: u32,
    w: i32,
    u_a: i32,
    u_b: i32,
    la: i32,
    lb: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CertSeg {
    a_start: u32,
    b_start: u32,
    len: u32,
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

struct State {
    heap_end: usize,
    out_ptr: usize,
    out_pos: usize,
    ht_ptr: usize,
    ht_cap: usize,
    cnt_ptr: usize,
    in_ptr: usize,
    in_cap: usize,
    in_pos: usize,
    in_end: usize,
    in_eof: bool,
    txt_base: usize,
    id_ptr: usize,
    id_cap: usize,
    num_ids: u32,
    ida_ptr: usize,
    ida_cap: usize,
    idb_ptr: usize,
    idb_cap: usize,
    runs_ptr: usize,
    runs_cap: usize,
    segs_ptr: usize,
    segs_cap: usize,
    chg_ptr: usize,
    chg_cap: usize,
    chg_len: usize,
    myers_ptr: usize,
    myers_cap: usize,
    ctx_pre: [LineSlice; 3],
    ctx_pre_len: usize,
    ctx_suf: [LineSlice; 3],
    ctx_suf_len: usize,
}

static mut S: State = State {
    heap_end: 0,
    out_ptr: 0,
    out_pos: 0,
    ht_ptr: 0,
    ht_cap: 0,
    cnt_ptr: 0,
    in_ptr: 0,
    in_cap: 0,
    in_pos: 0,
    in_end: 0,
    in_eof: false,
    txt_base: 0,
    id_ptr: 0,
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
    if S.out_ptr != 0 {
        return;
    }
    let hb = (&__heap_base as *const u8) as usize;
    S.heap_end = (hb + 63) & !63;
    S.out_ptr = bump_alloc(OUT_CAP + 64, 64);
    S.ht_ptr = bump_alloc(HT_CAP_DEFAULT * 4, 64);
    S.ht_cap = HT_CAP_DEFAULT;
    S.cnt_ptr = bump_alloc(INIT_ID_CAP + 16, 64);
    S.in_ptr = bump_alloc(INIT_IN_CAP + 128, 64);
    S.in_cap = INIT_IN_CAP;
    S.id_ptr = bump_alloc((INIT_ID_CAP + 2) * core::mem::size_of::<IdEntry>(), 16);
    S.id_cap = INIT_ID_CAP;
    S.ida_ptr = bump_alloc(INIT_LINE_CAP * 4, 16);
    S.ida_cap = INIT_LINE_CAP;
    S.idb_ptr = bump_alloc(INIT_LINE_CAP * 4, 16);
    S.idb_cap = INIT_LINE_CAP;
    S.runs_ptr = bump_alloc(INIT_RUN_CAP * core::mem::size_of::<MatchRun>(), 16);
    S.runs_cap = INIT_RUN_CAP;
    S.segs_ptr = bump_alloc(INIT_RUN_CAP * core::mem::size_of::<CertSeg>(), 16);
    S.segs_cap = INIT_RUN_CAP;
    S.chg_ptr = bump_alloc(INIT_CHG_CAP * core::mem::size_of::<Change>(), 16);
    S.chg_cap = INIT_CHG_CAP;
    S.myers_ptr = bump_alloc(INIT_MYERS_CAP * 4, 16);
    S.myers_cap = INIT_MYERS_CAP;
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

#[inline(always)]
unsafe fn out_byte(b: u8) {
    if S.out_pos >= OUT_FLUSH_AT {
        out_flush();
    }
    *((S.out_ptr + S.out_pos) as *mut u8) = b;
    S.out_pos += 1;
}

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
unsafe fn write_u32_local(out_base: *mut u8, out_pos: &mut usize, mut v: u32) {
    let dst = out_base.add(*out_pos);
    if v < 10 {
        *dst = b'0' + v as u8;
        *out_pos += 1;
        return;
    }
    let mut buf = [0u8; 10];
    let mut i = 10usize;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    let len = 10 - i;
    core::ptr::copy_nonoverlapping(buf.as_ptr().add(i), dst, len);
    *out_pos += len;
}

// ============================================================================
// Streaming input buffer helpers
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn in_grow() {
    let new_cap = S.in_cap * 2;
    let new_ptr = bump_alloc(new_cap + 128, 64);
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
    loop {
        while S.in_pos < S.in_end {
            if *((S.in_ptr + S.in_pos) as *const u8) > b' ' {
                return;
            }
            S.in_pos += 1;
        }
        if !in_ensure_more(256 * 1024) {
            return;
        }
    }
}

#[inline(always)]
unsafe fn peek_byte() -> u8 {
    if S.in_pos >= S.in_end {
        in_ensure_more(256 * 1024);
        if S.in_pos >= S.in_end {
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
// Parallel O(1) Hash + Fast Equality + Tagged u32 Hash Table + L1 u8 Counts
// ============================================================================
#[inline(always)]
unsafe fn hash_line(ptr: *const u8, len: usize) -> u32 {
    if len >= 8 {
        let w0 = core::ptr::read_unaligned(ptr as *const u64);
        let w1 = core::ptr::read_unaligned(ptr.add((len >> 1) - 4) as *const u64);
        let w2 = core::ptr::read_unaligned(ptr.add(len - 8) as *const u64);
        let a = (w0 ^ (len as u64)).wrapping_mul(0xbf58476d1ce4e5b9);
        let b = w1.wrapping_mul(0x94d049bb133111eb);
        let c = w2.wrapping_mul(0x9e3779b97f4a7c15);
        let h = a ^ b ^ c;
        return (h ^ (h >> 32)) as u32;
    }
    if len > 0 {
        let mask = (1u64 << (len << 3)) - 1;
        let w0 = core::ptr::read_unaligned(ptr as *const u64) & mask;
        let h = (w0 ^ (len as u64)).wrapping_mul(0xbf58476d1ce4e5b9);
        return (h ^ (h >> 32)) as u32;
    }
    0x9e3779b9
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
        if i < len {
            if v128_any_true(v128_xor(
                v128_load(a.add(len - 16) as *const v128),
                v128_load(b.add(len - 16) as *const v128),
            )) {
                return false;
            }
        }
        return true;
    }
    if len >= 8 {
        return core::ptr::read_unaligned(a as *const u64) == core::ptr::read_unaligned(b as *const u64)
            && core::ptr::read_unaligned(a.add(len - 8) as *const u64)
                == core::ptr::read_unaligned(b.add(len - 8) as *const u64);
    }
    if len >= 4 {
        return core::ptr::read_unaligned(a as *const u32) == core::ptr::read_unaligned(b as *const u32)
            && core::ptr::read_unaligned(a.add(len - 4) as *const u32)
                == core::ptr::read_unaligned(b.add(len - 4) as *const u32);
    }
    let mut i = 0usize;
    while i < len {
        if *a.add(i) != *b.add(i) { return false; }
        i += 1;
    }
    true
}

#[cold]
#[inline(never)]
unsafe fn grow_ids() {
    let new_cap = S.id_cap * 2;
    let new_id = bump_alloc((new_cap + 2) * core::mem::size_of::<IdEntry>(), 16);
    core::ptr::copy_nonoverlapping(S.id_ptr as *const IdEntry, new_id as *mut IdEntry, (S.num_ids as usize) + 1);
    let new_cnt = bump_alloc(new_cap + 16, 64);
    core::ptr::copy_nonoverlapping(S.cnt_ptr as *const u8, new_cnt as *mut u8, (S.num_ids as usize) + 1);
    S.id_ptr = new_id;
    S.cnt_ptr = new_cnt;
    S.id_cap = new_cap;
}

#[cold]
#[inline(never)]
unsafe fn rehash_ht() {
    let new_cap = S.ht_cap * 2;
    let new_ptr = bump_alloc(new_cap * 4, 64);
    core::ptr::write_bytes(new_ptr as *mut u8, 0, new_cap * 4);
    let ht = new_ptr as *mut u32;
    let mask = new_cap - 1;
    let ids = S.id_ptr as *const IdEntry;
    let base = S.txt_base as *const u8;
    for id in 1..=S.num_ids {
        let e = *ids.add(id as usize);
        let h = hash_line(base.add(e.off as usize), (e.len_nl >> 1) as usize);
        let tag = h & 0xFFF0_0000;
        let mut slot = (h as usize) & mask;
        while *ht.add(slot) != 0 { slot = (slot + 1) & mask; }
        *ht.add(slot) = tag | id;
    }
    S.ht_ptr = new_ptr;
    S.ht_cap = new_cap;
}

#[inline(never)]
unsafe fn intern_hashed(off: u32, len_nl: u32, mode: u8, h: u32) -> u32 {
    if ((S.num_ids as usize) * 4) >= (S.ht_cap * 3) { rehash_ht(); }
    if (S.num_ids as usize) + 2 >= S.id_cap { grow_ids(); }
    let base = S.txt_base as *const u8;
    let ptr = base.add(off as usize);
    let len = (len_nl >> 1) as usize;
    let tag = h & 0xFFF0_0000;
    let mask = S.ht_cap - 1;
    let ht = S.ht_ptr as *mut u32;
    let ids = S.id_ptr as *mut IdEntry;
    let cnts = S.cnt_ptr as *mut u8;
    let mut slot = (h as usize) & mask;
    loop {
        let v = *ht.add(slot);
        if v == 0 {
            S.num_ids += 1;
            let id = S.num_ids;
            *ids.add(id as usize) = IdEntry { off, len_nl };
            *cnts.add(id as usize) = if mode == 3 { 5 } else if mode == 1 { 1 } else { 4 };
            *ht.add(slot) = tag | id;
            return id;
        }
        if (v & 0xFFF0_0000) == tag {
            let id = v & 0x000F_FFFF;
            let e = *ids.add(id as usize);
            if e.len_nl == len_nl {
                let q = base.add(e.off as usize);
                let eq = if len <= 8 {
                    let m = if len == 8 { u64::MAX } else { (1u64 << (len << 3)) - 1 };
                    ((core::ptr::read_unaligned(ptr as *const u64)
                        ^ core::ptr::read_unaligned(q as *const u64))
                        & m)
                        == 0
                } else if len <= 16 {
                    core::ptr::read_unaligned(ptr as *const u64) == core::ptr::read_unaligned(q as *const u64)
                        && core::ptr::read_unaligned(ptr.add(len - 8) as *const u64)
                            == core::ptr::read_unaligned(q.add(len - 8) as *const u64)
                } else {
                    bytes_eq(ptr, q, len)
                };
                if eq {
                    let c = cnts.add(id as usize);
                    let m = *c;
                    let mut ca = m & 3;
                    let mut cb = (m >> 2) & 3;
                    if (mode & 1) != 0 && ca < 2 { ca += 1; }
                    if (mode & 2) != 0 && cb < 2 { cb += 1; }
                    *c = (cb << 2) | ca;
                    return id;
                }
            }
        }
        slot = (slot + 1) & mask;
    }
}

#[inline(always)]
unsafe fn intern_line(off: u32, len: u32, no_nl: u32, mode: u8) -> u32 {
    let h = hash_line((S.txt_base as *const u8).add(off as usize), len as usize);
    intern_hashed(off, (len << 1) | no_nl, mode, h)
}

#[cold]
#[inline(never)]
unsafe fn grow_ida(len: usize) {
    let new_cap = S.ida_cap * 2;
    let new_ptr = bump_alloc(new_cap * 4, 16);
    core::ptr::copy_nonoverlapping(S.ida_ptr as *const u32, new_ptr as *mut u32, len);
    S.ida_ptr = new_ptr;
    S.ida_cap = new_cap;
}

#[cold]
#[inline(never)]
unsafe fn grow_idb(len: usize) {
    let new_cap = S.idb_cap * 2;
    let new_ptr = bump_alloc(new_cap * 4, 16);
    core::ptr::copy_nonoverlapping(S.idb_ptr as *const u32, new_ptr as *mut u32, len);
    S.idb_ptr = new_ptr;
    S.idb_cap = new_cap;
}

#[inline(always)]
unsafe fn push_ida(len: &mut usize, id: u32) {
    if *len >= S.ida_cap { grow_ida(*len); }
    *((S.ida_ptr as *mut u32).add(*len)) = id;
    *len += 1;
}

#[inline(always)]
unsafe fn push_idb(len: &mut usize, id: u32) {
    if *len >= S.idb_cap { grow_idb(*len); }
    *((S.idb_ptr as *mut u32).add(*len)) = id;
    *len += 1;
}

#[cold]
#[inline(never)]
unsafe fn grow_runs(len: usize) {
    let new_cap = S.runs_cap * 2;
    let new_ptr = bump_alloc(new_cap * core::mem::size_of::<MatchRun>(), 16);
    core::ptr::copy_nonoverlapping(S.runs_ptr as *const MatchRun, new_ptr as *mut MatchRun, len);
    S.runs_ptr = new_ptr;
    S.runs_cap = new_cap;
}

#[inline(always)]
unsafe fn push_run(len: &mut usize, a_start: u32, b_start: u32, rlen: u32) {
    if rlen == 0 { return; }
    if *len >= S.runs_cap { grow_runs(*len); }
    *((S.runs_ptr as *mut MatchRun).add(*len)) = MatchRun {
        a_start, b_start, len: rlen, w: 0, u_a: 0, u_b: 0, la: 0, lb: 0,
    };
    *len += 1;
}

#[cold]
#[inline(never)]
unsafe fn grow_segs(len: usize) {
    let new_cap = S.segs_cap * 2;
    let new_ptr = bump_alloc(new_cap * core::mem::size_of::<CertSeg>(), 16);
    core::ptr::copy_nonoverlapping(S.segs_ptr as *const CertSeg, new_ptr as *mut CertSeg, len);
    S.segs_ptr = new_ptr;
    S.segs_cap = new_cap;
}

#[inline(always)]
unsafe fn push_seg(len: &mut usize, a_start: u32, b_start: u32, slen: u32) {
    if *len >= S.segs_cap { grow_segs(*len); }
    *((S.segs_ptr as *mut CertSeg).add(*len)) = CertSeg { a_start, b_start, len: slen };
    *len += 1;
}

// ============================================================================
// Escaped JSON line scanner
// ============================================================================
#[inline(always)]
unsafe fn is_escaped_line_start(base: *const u8, start: usize, p: usize) -> bool {
    if p == start { return true; }
    if p < start + 2 || *base.add(p - 1) != b'n' || *base.add(p - 2) != b'\\' { return false; }
    let mut bs = 0usize;
    let mut k = p - 2;
    while k > start && *base.add(k - 1) == b'\\' { bs += 1; k -= 1; }
    (bs & 1) == 0
}

#[inline(never)]
unsafe fn next_line_end_escaped(base: *const u8, p: usize, end: usize) -> (usize, bool, bool) {
    let bs_splat = i8x16_splat(b'\\' as i8);
    let mut cur = p;
    while cur + 16 <= end {
        let v = v128_load(base.add(cur) as *const v128);
        let mut m = i8x16_bitmask(i8x16_eq(v, bs_splat)) as u32;
        let mut step = 16usize;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            let pos = cur + tz;
            if pos + 1 < end {
                let nxt = *base.add(pos + 1);
                if nxt == b'n' { return (pos + 2, true, false); }
                if nxt == b'u' || nxt == b'/' { return (pos, false, true); }
                if nxt == b'\\' {
                    if tz + 1 < 16 { m &= !(1u32 << (tz + 1)); } else { step = 17; break; }
                }
            }
            m &= m - 1;
        }
        cur += step;
    }
    while cur < end {
        if *base.add(cur) == b'\\' && cur + 1 < end {
            let nxt = *base.add(cur + 1);
            if nxt == b'n' { return (cur + 2, true, false); }
            if nxt == b'u' || nxt == b'/' { return (cur, false, true); }
            cur += 2;
        } else {
            cur += 1;
        }
    }
    (end, false, false)
}

// Check if 16 bytes match at (pa, pb) (or exact remaining tail if < 16 bytes left)
#[inline(always)]
unsafe fn sync_hit_16(base: *const u8, pa: usize, a_end: usize, pb: usize, b_end: usize) -> bool {
    let ra = a_end - pa;
    let rb = b_end - pb;
    if ra >= 16 && rb >= 16 {
        return !v128_any_true(v128_xor(
            v128_load(base.add(pa) as *const v128),
            v128_load(base.add(pb) as *const v128),
        ));
    }
    ra == rb && ra > 0 && bytes_eq(base.add(pa), base.add(pb), ra)
}

// ============================================================================
// Outlined Step B: Outer LCP + Outer LCS (keeps hot Block-Sync loop TINY!)
// ============================================================================
#[inline(never)]
unsafe fn trim_outer_lcp_lcs_escaped(
    a_off: usize,
    a_end: usize,
    b_off: usize,
    b_end: usize,
) -> Result<(u32, u32, usize, usize, usize, usize), ()> {
    let base = S.txt_base as *const u8;
    let bs_splat = i8x16_splat(b'\\' as i8);
    let zero_splat = i8x16_splat(0);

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
        let b0 = v128_load(base.add(pb) as *const v128);
        let a1 = v128_load(base.add(pa + 16) as *const v128);
        let b1 = v128_load(base.add(pb + 16) as *const v128);
        let a2 = v128_load(base.add(pa + 32) as *const v128);
        let b2 = v128_load(base.add(pb + 32) as *const v128);
        let a3 = v128_load(base.add(pa + 48) as *const v128);
        let b3 = v128_load(base.add(pb + 48) as *const v128);
        let d0 = v128_xor(a0, b0);
        let d1 = v128_xor(a1, b1);
        let d2 = v128_xor(a2, b2);
        let d3 = v128_xor(a3, b3);
        let mut limit = 64usize;
        if v128_any_true(v128_or(v128_or(d0, d1), v128_or(d2, d3))) {
            let dm = (i8x16_bitmask(i8x16_ne(d0, zero_splat)) as u64)
                | ((i8x16_bitmask(i8x16_ne(d1, zero_splat)) as u64) << 16)
                | ((i8x16_bitmask(i8x16_ne(d2, zero_splat)) as u64) << 32)
                | ((i8x16_bitmask(i8x16_ne(d3, zero_splat)) as u64) << 48);
            limit = dm.trailing_zeros() as usize;
            lcp_done = true;
        }
        let mut mask = (i8x16_bitmask(i8x16_eq(a0, bs_splat)) as u64)
            | ((i8x16_bitmask(i8x16_eq(a1, bs_splat)) as u64) << 16)
            | ((i8x16_bitmask(i8x16_eq(a2, bs_splat)) as u64) << 32)
            | ((i8x16_bitmask(i8x16_eq(a3, bs_splat)) as u64) << 48);
        if limit < 64 { mask &= (1u64 << limit) - 1; }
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
        let (next_a, has_nl, nc) = next_line_end_escaped(base, suf_a_start, a_end);
        if nc { return Err(()); }
        if !has_nl { suf_a_start = a_end; suf_b_start = b_end; break; }
        let step = next_a - suf_a_start;
        suf_a_start += step; suf_b_start += step;
    }

    let mut suf_lines: u32 = 0;
    S.ctx_suf_len = 0;
    let mut p = suf_a_start;
    while p < a_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, p, a_end);
        if nc { return Err(()); }
        if S.ctx_suf_len < 3 {
            S.ctx_suf[S.ctx_suf_len] = LineSlice { off: p as u32, len: (ne - p) as u32, no_nl: if has_nl { 0 } else { 1 } };
            S.ctx_suf_len += 1;
        }
        suf_lines += 1; p = ne;
    }

    Ok((lcp_lines, suf_lines, mid_a_start, suf_a_start, mid_b_start, suf_b_start))
}

// ============================================================================
// Outlined Cold Wide Resync (48 lines, only called ~3% of edits: moved blocks!)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn resync_wide_escaped(
    base: *const u8,
    ca: usize,
    mid_a_end: usize,
    cb: usize,
    mid_b_end: usize,
    na: &mut usize,
    nb: &mut usize,
) -> Result<(usize, usize), ()> {
    const W: usize = 48;
    let mut wa_off = [0usize; W + 1];
    let mut wa_end = [0usize; W];
    let mut wa_nl = [0u8; W];
    let mut wa_hash = [0u32; W];
    let mut wb_off = [0usize; W + 1];
    let mut wb_end = [0usize; W];
    let mut wb_nl = [0u8; W];
    let mut wb_hash = [0u32; W];

    let mut cnt_a = 0usize;
    let mut pa = ca;
    while cnt_a < W && pa < mid_a_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, pa, mid_a_end);
        if nc { return Err(()); }
        wa_off[cnt_a] = pa; wa_end[cnt_a] = ne;
        wa_nl[cnt_a] = if has_nl { 0 } else { 1 };
        wa_hash[cnt_a] = hash_line(base.add(pa), ne - pa);
        cnt_a += 1; pa = ne;
    }
    wa_off[cnt_a] = pa;

    let mut cnt_b = 0usize;
    let mut pb = cb;
    while cnt_b < W && pb < mid_b_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, pb, mid_b_end);
        if nc { return Err(()); }
        wb_off[cnt_b] = pb; wb_end[cnt_b] = ne;
        wb_nl[cnt_b] = if has_nl { 0 } else { 1 };
        wb_hash[cnt_b] = hash_line(base.add(pb), ne - pb);
        cnt_b += 1; pb = ne;
    }
    wb_off[cnt_b] = pb;

    let mut best_da = cnt_a;
    let mut best_db = cnt_b;
    if cnt_a >= 2 && cnt_b >= 2 {
        let mut mini_ht = [0xFFFFu16; 128];
        let mut pair_ha = [0u32; W];
        for da in 0..(cnt_a - 1) {
            let ph = wa_hash[da].wrapping_mul(0x9e3779b1) ^ wa_hash[da + 1];
            pair_ha[da] = ph;
            let mut s = (ph as usize) & 127;
            while mini_ht[s] != 0xFFFF { s = (s + 1) & 127; }
            mini_ht[s] = da as u16;
        }
        let mut best_sum = usize::MAX;
        for db in 0..(cnt_b - 1) {
            if db >= best_sum { break; }
            let ph = wb_hash[db].wrapping_mul(0x9e3779b1) ^ wb_hash[db + 1];
            let mut s = (ph as usize) & 127;
            while mini_ht[s] != 0xFFFF {
                let da = mini_ht[s] as usize;
                if da + db < best_sum
                    && pair_ha[da] == ph
                    && wa_hash[da] == wb_hash[db]
                    && (wa_end[da] - wa_off[da]) == (wb_end[db] - wb_off[db])
                    && wa_nl[da] == wb_nl[db]
                    && wa_hash[da + 1] == wb_hash[db + 1]
                    && (wa_end[da + 1] - wa_off[da + 1]) == (wb_end[db + 1] - wb_off[db + 1])
                    && wa_nl[da + 1] == wb_nl[db + 1]
                    && bytes_eq(base.add(wa_off[da]), base.add(wb_off[db]), wa_end[da] - wa_off[da])
                    && bytes_eq(base.add(wa_off[da + 1]), base.add(wb_off[db + 1]), wa_end[da + 1] - wa_off[da + 1])
                {
                    best_sum = da + db;
                    best_da = da;
                    best_db = db;
                }
                s = (s + 1) & 127;
            }
        }
    }

    for k in 0..best_da {
        let len_nl = (((wa_end[k] - wa_off[k]) as u32) << 1) | (wa_nl[k] as u32);
        push_ida(na, intern_hashed(wa_off[k] as u32, len_nl, 1, wa_hash[k]));
    }
    for k in 0..best_db {
        let len_nl = (((wb_end[k] - wb_off[k]) as u32) << 1) | (wb_nl[k] as u32);
        push_idb(nb, intern_hashed(wb_off[k] as u32, len_nl, 2, wb_hash[k]));
    }
    Ok((wa_off[best_da], wb_off[best_db]))
}

// Outlined medium resync (multi-line 2..5 edits + 5..36 moved-block single-side scan)
// Only called on ~25% of edits -> zero stack array init on the ~75% 1-line edits!
#[inline(never)]
unsafe fn resync_medium_escaped(
    base: *const u8,
    ca: usize,
    a1: usize,
    anl0: u8,
    cnt_a_init: usize,
    mid_a_end: usize,
    cb: usize,
    b1: usize,
    bnl0: u8,
    cnt_b_init: usize,
    mid_b_end: usize,
    na: &mut usize,
    nb: &mut usize,
) -> Result<(usize, usize), ()> {
    const M: usize = 36;
    let mut ao = [0usize; M + 1];
    let mut anl = [0u8; M];
    let mut bo = [0usize; M + 1];
    let mut bnl = [0u8; M];
    ao[0] = ca; ao[1] = a1; anl[0] = anl0;
    bo[0] = cb; bo[1] = b1; bnl[0] = bnl0;
    let mut cnt_a = cnt_a_init;
    let mut cnt_b = cnt_b_init;

    let mut pa = ao[cnt_a];
    while cnt_a < 4 && pa < mid_a_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, pa, mid_a_end);
        if nc { return Err(()); }
        anl[cnt_a] = if has_nl { 0 } else { 1 };
        cnt_a += 1; ao[cnt_a] = ne; pa = ne;
    }
    let mut pb = bo[cnt_b];
    while cnt_b < 4 && pb < mid_b_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, pb, mid_b_end);
        if nc { return Err(()); }
        bnl[cnt_b] = if has_nl { 0 } else { 1 };
        cnt_b += 1; bo[cnt_b] = ne; pb = ne;
    }

    let mut best_da = 0usize;
    let mut best_db = 0usize;
    let mut found = false;

    's2: for dist in 2usize..=5 {
        let da_max = dist.min(cnt_a);
        let da_min = dist.saturating_sub(cnt_b);
        for da in da_min..=da_max {
            let db = dist - da;
            if ao[da] < mid_a_end && bo[db] < mid_b_end
                && sync_hit_16(base, ao[da], mid_a_end, bo[db], mid_b_end)
            {
                best_da = da; best_db = db; found = true; break 's2;
            }
        }
    }

    // Fast moved-block / run-grow-shrink scan: check (da, 0), (0, db), (da, 1), (1, db) up to 36 lines!
    if !found {
        let has_b0 = mid_b_end - bo[0] >= 16;
        let has_a0 = mid_a_end - ao[0] >= 16;
        let vb0 = if has_b0 { v128_load(base.add(bo[0]) as *const v128) } else { i8x16_splat(0) };
        let va0 = if has_a0 { v128_load(base.add(ao[0]) as *const v128) } else { i8x16_splat(0) };
        let has_b1 = cnt_b >= 1 && mid_b_end - bo[1] >= 16;
        let has_a1 = cnt_a >= 1 && mid_a_end - ao[1] >= 16;
        let vb1 = if has_b1 { v128_load(base.add(bo[1]) as *const v128) } else { i8x16_splat(0) };
        let va1 = if has_a1 { v128_load(base.add(ao[1]) as *const v128) } else { i8x16_splat(0) };

        for step in 5usize..=M {
            if cnt_a < step && pa < mid_a_end {
                let (ne, has_nl, nc) = next_line_end_escaped(base, pa, mid_a_end);
                if nc { return Err(()); }
                anl[cnt_a] = if has_nl { 0 } else { 1 };
                cnt_a += 1; ao[cnt_a] = ne; pa = ne;
                if pa + 16 <= mid_a_end {
                    let va = v128_load(base.add(pa) as *const v128);
                    if has_b0 && !v128_any_true(v128_xor(va, vb0)) {
                        best_da = cnt_a; best_db = 0; found = true; break;
                    }
                    if has_b1 && !v128_any_true(v128_xor(va, vb1)) {
                        best_da = cnt_a; best_db = 1; found = true; break;
                    }
                } else if pa < mid_a_end && sync_hit_16(base, pa, mid_a_end, bo[0], mid_b_end) {
                    best_da = cnt_a; best_db = 0; found = true; break;
                }
            }
            if cnt_b < step && pb < mid_b_end {
                let (ne, has_nl, nc) = next_line_end_escaped(base, pb, mid_b_end);
                if nc { return Err(()); }
                bnl[cnt_b] = if has_nl { 0 } else { 1 };
                cnt_b += 1; bo[cnt_b] = ne; pb = ne;
                if pb + 16 <= mid_b_end {
                    let vb = v128_load(base.add(pb) as *const v128);
                    if has_a0 && !v128_any_true(v128_xor(vb, va0)) {
                        best_da = 0; best_db = cnt_b; found = true; break;
                    }
                    if has_a1 && !v128_any_true(v128_xor(vb, va1)) {
                        best_da = 1; best_db = cnt_b; found = true; break;
                    }
                } else if pb < mid_b_end && sync_hit_16(base, ao[0], mid_a_end, pb, mid_b_end) {
                    best_da = 0; best_db = cnt_b; found = true; break;
                }
            }
            if pa >= mid_a_end && pb >= mid_b_end { break; }
        }
    }

    if !found {
        return resync_wide_escaped(base, ca, mid_a_end, cb, mid_b_end, na, nb);
    }

    for k in 0..best_da {
        push_ida(na, intern_line(ao[k] as u32, (ao[k + 1] - ao[k]) as u32, anl[k] as u32, 1));
    }
    for k in 0..best_db {
        push_idb(nb, intern_line(bo[k] as u32, (bo[k + 1] - bo[k]) as u32, bnl[k] as u32, 2));
    }
    Ok((ao[best_da], bo[best_db]))
}

// Zero-array 1-line fast resync (~75% of all edits finish here with zero stack init!)
#[inline(never)]
unsafe fn resync_fast_escaped(
    base: *const u8,
    ca: usize,
    mid_a_end: usize,
    cb: usize,
    mid_b_end: usize,
    na: &mut usize,
    nb: &mut usize,
) -> Result<(usize, usize), ()> {
    let mut a1 = ca;
    let mut anl0 = 0u8;
    let mut cnt_a = 0usize;
    if ca < mid_a_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, ca, mid_a_end);
        if nc { return Err(()); }
        a1 = ne; anl0 = if has_nl { 0 } else { 1 }; cnt_a = 1;
    }
    let mut b1 = cb;
    let mut bnl0 = 0u8;
    let mut cnt_b = 0usize;
    if cb < mid_b_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, cb, mid_b_end);
        if nc { return Err(()); }
        b1 = ne; bnl0 = if has_nl { 0 } else { 1 }; cnt_b = 1;
    }

    if cnt_a >= 1 && cnt_b >= 1 && sync_hit_16(base, a1, mid_a_end, b1, mid_b_end) {
        push_ida(na, intern_line(ca as u32, (a1 - ca) as u32, anl0 as u32, 1));
        push_idb(nb, intern_line(cb as u32, (b1 - cb) as u32, bnl0 as u32, 2));
        return Ok((a1, b1));
    }
    if cnt_a >= 1 && sync_hit_16(base, a1, mid_a_end, cb, mid_b_end) {
        push_ida(na, intern_line(ca as u32, (a1 - ca) as u32, anl0 as u32, 1));
        return Ok((a1, cb));
    }
    if cnt_b >= 1 && sync_hit_16(base, ca, mid_a_end, b1, mid_b_end) {
        push_idb(nb, intern_line(cb as u32, (b1 - cb) as u32, bnl0 as u32, 2));
        return Ok((ca, b1));
    }

    resync_medium_escaped(base, ca, a1, anl0, cnt_a, mid_a_end, cb, b1, bnl0, cnt_b, mid_b_end, na, nb)
}

#[inline(always)]
unsafe fn intern_synced_fast(
    base: *const u8,
    ht: *mut u32,
    ht_mask: usize,
    ids: *mut IdEntry,
    cnts: *mut u8,
    num_ids: &mut u32,
    off: u32,
    len: u32,
) -> u32 {
    let ptr = base.add(off as usize);
    let ulen = len as usize;
    let h = hash_line(ptr, ulen);
    let tag = h & 0xFFF0_0000;
    let len_nl = len << 1;
    let mut slot = (h as usize) & ht_mask;
    loop {
        let v = *ht.add(slot);
        if v == 0 {
            *num_ids += 1;
            let id = *num_ids;
            *ids.add(id as usize) = IdEntry { off, len_nl };
            *cnts.add(id as usize) = 5;
            *ht.add(slot) = tag | id;
            return id;
        }
        if (v & 0xFFF0_0000) == tag {
            let id = v & 0x000F_FFFF;
            let e = *ids.add(id as usize);
            if e.len_nl == len_nl {
                let q = base.add(e.off as usize);
                let eq = if ulen <= 8 {
                    let mask = if ulen == 8 { u64::MAX } else { (1u64 << (ulen << 3)) - 1 };
                    ((core::ptr::read_unaligned(ptr as *const u64)
                        ^ core::ptr::read_unaligned(q as *const u64))
                        & mask)
                        == 0
                } else if ulen <= 16 {
                    core::ptr::read_unaligned(ptr as *const u64) == core::ptr::read_unaligned(q as *const u64)
                        && core::ptr::read_unaligned(ptr.add(ulen - 8) as *const u64)
                            == core::ptr::read_unaligned(q.add(ulen - 8) as *const u64)
                } else {
                    bytes_eq(ptr, q, ulen)
                };
                if eq {
                    // Mode 3 on an already-existing ID always yields both >= 1 and at least one >= 2!
                    *cnts.add(id as usize) = 10;
                    return id;
                }
            }
        }
        slot = (slot + 1) & ht_mask;
    }
}

// ============================================================================
// SUPER-COMPACT HOT LOOP: 64B SIMD Block-Sync (~2 KB -> zero Liftoff spills!)
// ============================================================================
#[inline(never)]
unsafe fn scan_and_block_sync_escaped(
    a_off: usize,
    a_end: usize,
    b_off: usize,
    b_end: usize,
) -> Result<(u32, u32, usize, usize, usize, usize), ()> {
    let (lcp_lines, suf_lines, mid_a_start, mid_a_end, mid_b_start, mid_b_end) =
        trim_outer_lcp_lcs_escaped(a_off, a_end, b_off, b_end)?;
    if mid_a_start == mid_a_end && mid_b_start == mid_b_end {
        return Ok((lcp_lines, suf_lines, 0, 0, 0, 0));
    }

    let base = S.txt_base as *const u8;
    core::ptr::write_bytes(S.ht_ptr as *mut u8, 0, S.ht_cap * 4);
    S.num_ids = 0;

    let mut na: usize = 0;
    let mut nb: usize = 0;
    let mut nruns: usize = 0;
    let mut total_synced: usize = 0;

    if mid_a_start == mid_a_end {
        let mut p = mid_b_start;
        while p < mid_b_end {
            let (ne, has_nl, nc) = next_line_end_escaped(base, p, mid_b_end);
            if nc { return Err(()); }
            push_idb(&mut nb, intern_line(p as u32, (ne - p) as u32, if has_nl { 0 } else { 1 }, 2));
            p = ne;
        }
        return Ok((lcp_lines, suf_lines, 0, nb, 0, 0));
    }
    if mid_b_start == mid_b_end {
        let mut p = mid_a_start;
        while p < mid_a_end {
            let (ne, has_nl, nc) = next_line_end_escaped(base, p, mid_a_end);
            if nc { return Err(()); }
            push_ida(&mut na, intern_line(p as u32, (ne - p) as u32, if has_nl { 0 } else { 1 }, 1));
            p = ne;
        }
        return Ok((lcp_lines, suf_lines, na, 0, 0, 0));
    }

    let bs_splat = i8x16_splat(b'\\' as i8);
    let zero_splat = i8x16_splat(0);

    let mut ca = mid_a_start;
    let mut cb = mid_b_start;

    let mut ht_p = S.ht_ptr as *mut u32;
    let mut ht_mask = S.ht_cap - 1;
    let mut ht_limit = (S.ht_cap * 3) >> 2;
    let mut ids_p = S.id_ptr as *mut IdEntry;
    let mut cnts_p = S.cnt_ptr as *mut u8;
    let mut id_limit = S.id_cap - 64;
    let mut ida_p = S.ida_ptr as *mut u32;
    let mut ida_limit = S.ida_cap - 64;
    let mut idb_p = S.idb_ptr as *mut u32;
    let mut idb_limit = S.idb_cap - 64;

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
            let mut num_ids = S.num_ids;

            while !diverged && sa + 64 <= mid_a_end && sb + 64 <= mid_b_end {
                if na >= ida_limit || nb >= idb_limit || (num_ids as usize) + 64 >= ht_limit || (num_ids as usize) >= id_limit {
                    S.num_ids = num_ids;
                    if na >= ida_limit { grow_ida(na); ida_p = S.ida_ptr as *mut u32; ida_limit = S.ida_cap - 64; }
                    if nb >= idb_limit { grow_idb(nb); idb_p = S.idb_ptr as *mut u32; idb_limit = S.idb_cap - 64; }
                    if (num_ids as usize) + 64 >= ht_limit { rehash_ht(); ht_p = S.ht_ptr as *mut u32; ht_mask = S.ht_cap - 1; ht_limit = (S.ht_cap * 3) >> 2; }
                    if (num_ids as usize) >= id_limit { grow_ids(); ids_p = S.id_ptr as *mut IdEntry; cnts_p = S.cnt_ptr as *mut u8; id_limit = S.id_cap - 64; }
                }

                let a0 = v128_load(base.add(sa) as *const v128);
                let b0 = v128_load(base.add(sb) as *const v128);
                let a1 = v128_load(base.add(sa + 16) as *const v128);
                let b1 = v128_load(base.add(sb + 16) as *const v128);
                let a2 = v128_load(base.add(sa + 32) as *const v128);
                let b2 = v128_load(base.add(sb + 32) as *const v128);
                let a3 = v128_load(base.add(sa + 48) as *const v128);
                let b3 = v128_load(base.add(sb + 48) as *const v128);

                let d0 = v128_xor(a0, b0);
                let d1 = v128_xor(a1, b1);
                let d2 = v128_xor(a2, b2);
                let d3 = v128_xor(a3, b3);
                let mut limit = 64usize;
                if v128_any_true(v128_or(v128_or(d0, d1), v128_or(d2, d3))) {
                    let dm = (i8x16_bitmask(i8x16_ne(d0, zero_splat)) as u64)
                        | ((i8x16_bitmask(i8x16_ne(d1, zero_splat)) as u64) << 16)
                        | ((i8x16_bitmask(i8x16_ne(d2, zero_splat)) as u64) << 32)
                        | ((i8x16_bitmask(i8x16_ne(d3, zero_splat)) as u64) << 48);
                    limit = dm.trailing_zeros() as usize;
                    diverged = true;
                }

                let mut bs_mask = (i8x16_bitmask(i8x16_eq(a0, bs_splat)) as u64)
                    | ((i8x16_bitmask(i8x16_eq(a1, bs_splat)) as u64) << 16)
                    | ((i8x16_bitmask(i8x16_eq(a2, bs_splat)) as u64) << 32)
                    | ((i8x16_bitmask(i8x16_eq(a3, bs_splat)) as u64) << 48);
                if limit < 64 {
                    bs_mask &= (1u64 << limit) - 1;
                }
                if skip_bs {
                    bs_mask &= !1u64;
                    skip_bs = false;
                }

                while bs_mask != 0 {
                    let tz = bs_mask.trailing_zeros() as usize;
                    let pos = sa + tz;
                    if pos + 1 < sa + limit {
                        let nxt = *base.add(pos + 1);
                        if nxt == b'n' {
                            let lend = pos + 2;
                            let llen = (lend - lsa) as u32;
                            let id = intern_synced_fast(base, ht_p, ht_mask, ids_p, cnts_p, &mut num_ids, lsa as u32, llen);
                            *ida_p.add(na) = id; *idb_p.add(nb) = id;
                            na += 1; nb += 1; lsb += llen as usize; lsa = lend;
                        } else if nxt == b'r' {
                            // fast skip CR
                        } else if nxt == b'u' || nxt == b'/' {
                            S.num_ids = num_ids; return Err(());
                        } else if nxt == b'\\' {
                            if tz + 1 < 64 { bs_mask &= !(1u64 << (tz + 1)); } else { skip_bs = true; }
                        }
                    } else if !diverged && sa + 64 < mid_a_end && sb + 64 < mid_b_end {
                        let nxt_a = *base.add(pos + 1);
                        if nxt_a == *base.add(sb + 64) {
                            if nxt_a == b'n' {
                                let lend = pos + 2;
                                let llen = (lend - lsa) as u32;
                                S.num_ids = num_ids;
                                let id = intern_line(lsa as u32, llen, 0, 3);
                                num_ids = S.num_ids;
                                ht_p = S.ht_ptr as *mut u32; ht_mask = S.ht_cap - 1; ht_limit = (S.ht_cap * 3) >> 2;
                                ids_p = S.id_ptr as *mut IdEntry; cnts_p = S.cnt_ptr as *mut u8; id_limit = S.id_cap - 64;
                                *ida_p.add(na) = id; *idb_p.add(nb) = id;
                                na += 1; nb += 1; lsb += llen as usize; lsa = lend;
                            } else if nxt_a == b'u' || nxt_a == b'/' {
                                S.num_ids = num_ids; return Err(());
                            } else if nxt_a == b'\\' { skip_bs = true; }
                        } else { diverged = true; }
                    }
                    bs_mask &= bs_mask - 1;
                }

                if diverged { break; }
                sa += 64; sb += 64;
            }
            S.num_ids = num_ids;

            if !diverged {
                if skip_bs { sa += 1; sb += 1; }
                while sa < mid_a_end && sb < mid_b_end && *base.add(sa) == *base.add(sb) {
                    if *base.add(sa) == b'\\' && sa + 1 < mid_a_end && sb + 1 < mid_b_end && *base.add(sa + 1) == *base.add(sb + 1) {
                        let nxt = *base.add(sa + 1);
                        if nxt == b'n' {
                            let lend = sa + 2;
                            let llen = (lend - lsa) as u32;
                            let id = intern_line(lsa as u32, llen, 0, 3);
                            push_ida(&mut na, id); push_idb(&mut nb, id);
                            lsb += llen as usize; lsa = lend;
                        } else if nxt == b'u' || nxt == b'/' { return Err(()); }
                        sa += 2; sb += 2; continue;
                    }
                    sa += 1; sb += 1;
                }
                if sa == mid_a_end && sb == mid_b_end && lsa < mid_a_end {
                    let llen = (mid_a_end - lsa) as u32;
                    let id = intern_line(lsa as u32, llen, 1, 3);
                    push_ida(&mut na, id); push_idb(&mut nb, id);
                    lsa = mid_a_end; lsb = mid_b_end;
                }
            }

            let rlen = na - run_start_a;
            if rlen > 0 {
                push_run(&mut nruns, run_start_a as u32, run_start_b as u32, rlen as u32);
                total_synced += rlen;
                ca = lsa; cb = lsb;
                if ca >= mid_a_end || cb >= mid_b_end { break; }
            }
        }

        // Fast direct-16B-SIMD resync (outlined so hot loop stays tiny!)
        let (nca, ncb) = resync_fast_escaped(base, ca, mid_a_end, cb, mid_b_end, &mut na, &mut nb)?;
        // Refresh cached pointers in case resync grew HT/IDs/IDA/IDB
        ht_p = S.ht_ptr as *mut u32;
        ht_mask = S.ht_cap - 1;
        ht_limit = (S.ht_cap * 3) >> 2;
        ids_p = S.id_ptr as *mut IdEntry;
        cnts_p = S.cnt_ptr as *mut u8;
        id_limit = S.id_cap - 64;
        ida_p = S.ida_ptr as *mut u32;
        ida_limit = S.ida_cap - 64;
        idb_p = S.idb_ptr as *mut u32;
        idb_limit = S.idb_cap - 64;
        if nca == ca && ncb == cb { break; }
        ca = nca; cb = ncb;
    }

    while ca < mid_a_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, ca, mid_a_end);
        if nc { return Err(()); }
        push_ida(&mut na, intern_line(ca as u32, (ne - ca) as u32, if has_nl { 0 } else { 1 }, 1));
        ca = ne;
    }
    while cb < mid_b_end {
        let (ne, has_nl, nc) = next_line_end_escaped(base, cb, mid_b_end);
        if nc { return Err(()); }
        push_idb(&mut nb, intern_line(cb as u32, (ne - cb) as u32, if has_nl { 0 } else { 1 }, 2));
        cb = ne;
    }

    Ok((lcp_lines, suf_lines, na, nb, nruns, total_synced))
}

// ============================================================================
// COLD PATH: Raw UTF-8 Scanner (solve.js & \uXXXX fallback)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn scan_raw_utf8(a_off: usize, a_end: usize, b_off: usize, b_end: usize) -> (u32, u32, usize, usize, usize, usize) {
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
    if mid_a_start == a_end && mid_b_start == b_end {
        S.ctx_suf_len = 0;
        return (lcp_lines, 0, 0, 0, 0, 0);
    }
    let mut ea = a_end;
    let mut eb = b_end;
    while ea > mid_a_start && eb > mid_b_start && *base.add(ea - 1) == *base.add(eb - 1) {
        ea -= 1; eb -= 1;
    }
    let mut sa_s = ea;
    let mut sb_s = eb;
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
    let mut suf_lines = 0u32;
    S.ctx_suf_len = 0;
    {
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
    core::ptr::write_bytes(S.ht_ptr as *mut u8, 0, S.ht_cap * 4);
    S.num_ids = 0;
    let mut na = 0usize;
    let mut nb = 0usize;
    let mut p = mid_a_start;
    while p < sa_s {
        let mut q = p;
        while q < sa_s && *base.add(q) != b'\n' { q += 1; }
        let has_nl = q < sa_s;
        let ne = if has_nl { q + 1 } else { sa_s };
        push_ida(&mut na, intern_line(p as u32, (ne - p) as u32, if has_nl { 0 } else { 1 }, 1));
        p = ne;
    }
    let mut p = mid_b_start;
    while p < sb_s {
        let mut q = p;
        while q < sb_s && *base.add(q) != b'\n' { q += 1; }
        let has_nl = q < sb_s;
        let ne = if has_nl { q + 1 } else { sb_s };
        push_idb(&mut nb, intern_line(p as u32, (ne - p) as u32, if has_nl { 0 } else { 1 }, 2));
        p = ne;
    }
    (lcp_lines, suf_lines, na, nb, 0, 0)
}

// ============================================================================
// Cold Patience-LIS Fallback
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn rebuild_runs_via_patience_lis(na: usize, nb: usize) -> usize {
    let ida = S.ida_ptr as *const u32;
    let idb = S.idb_ptr as *const u32;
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
    let mut pi: i64 = -1;
    let mut pj: i64 = -1;
    let mut cra = 0u32;
    let mut crb = 0u32;
    let mut crl = 0u32;
    let emit_m = |nruns: &mut usize, cra: &mut u32, crb: &mut u32, crl: &mut u32, ma: u32, mb: u32| {
        if *crl > 0 && *cra + *crl == ma && *crb + *crl == mb { *crl += 1; }
        else { if *crl > 0 { push_run(nruns, *cra, *crb, *crl); } *cra = ma; *crb = mb; *crl = 1; }
    };
    for idx in 0..=tlen {
        let (ni, nj) = if idx < tlen { (*lis_a.add(idx) as usize, *lis_b.add(idx) as usize) } else { (na, nb) };
        let mut fi = (pi + 1) as usize;
        let mut fj = (pj + 1) as usize;
        while fi < ni && fj < nj && *ida.add(fi) == *idb.add(fj) {
            emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, fi as u32, fj as u32);
            fi += 1; fj += 1;
        }
        let mut bi = ni;
        let mut bj = nj;
        while bi > fi && bj > fj && *ida.add(bi - 1) == *idb.add(bj - 1) { bi -= 1; bj -= 1; }
        while bi < ni {
            emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, bi as u32, bj as u32);
            bi += 1; bj += 1;
        }
        if idx < tlen { emit_m(&mut nruns, &mut cra, &mut crb, &mut crl, ni as u32, nj as u32); }
        pi = ni as i64; pj = nj as i64;
    }
    if crl > 0 { push_run(&mut nruns, cra, crb, crl); }
    if S.heap_end == after_tmp { S.heap_end = saved_heap; }
    nruns
}

// ============================================================================
// Step D: Run-Collapsed Exact Kadane-Phi (100% L1-hot cnts[]!)
// ============================================================================
#[inline(never)]
unsafe fn compute_certified_splits(na: usize, nb: usize, nruns: usize) -> usize {
    if nruns == 0 { return 0; }
    let ida = S.ida_ptr as *const u32;
    let idb = S.idb_ptr as *const u32;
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
        for x in pa..sa { if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ua += 1; } }
        let mut ub: i32 = 0;
        for y in pb..sb { if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { ub += 1; } }
        let mut wr: i32 = 0;
        for x in sa..(sa + rlen) { if *cnts.add(*ida.add(x) as usize) == 5 { wr += 1; } }

        run.u_a = ua; run.u_b = ub; run.w = wr;
        let la = if r == 0 { ua } else { (la_prev - w_prev).max(0) + ua };
        let lb = if r == 0 { ub } else { (lb_prev - w_prev).max(0) + ub };
        run.la = la; run.lb = lb;
        la_prev = la; lb_prev = lb; w_prev = wr;
        pa = sa + rlen; pb = sb + rlen;
    }

    let mut ua_tail: i32 = 0;
    for x in pa..na { if (*cnts.add(*ida.add(x) as usize) & 12) != 0 { ua_tail += 1; } }
    let mut ub_tail: i32 = 0;
    for y in pb..nb { if (*cnts.add(*idb.add(y) as usize) & 3) != 0 { ub_tail += 1; } }

    let mut nsegs = 0usize;
    let mut rb_end = ub_tail;
    let mut ra_end = ua_tail;

    for r in (0..nruns).rev() {
        let run = *runs.add(r);
        let wr = run.w;
        if wr > 0 && run.la + rb_end <= wr && run.lb + ra_end <= wr {
            let p_lo = 0.max(run.la - 1).max(run.lb - 1);
            let p_hi = (wr - 1).min(wr - rb_end).min(wr - ra_end);
            if p_lo <= p_hi {
                let sa = run.a_start as usize;
                let sb = run.b_start as usize;
                let rlen = run.len as usize;
                let mut first_off = 0usize;
                let mut last_off = rlen - 1;
                if p_lo == 0 && p_hi == wr - 1 {
                    let mut off = 0usize;
                    while off < rlen {
                        if *cnts.add(*ida.add(sa + off) as usize) == 5 { first_off = off; break; }
                        off += 1;
                    }
                    let mut boff = rlen;
                    while boff > first_off {
                        boff -= 1;
                        if *cnts.add(*ida.add(sa + boff) as usize) == 5 { last_off = boff; break; }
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
                push_seg(&mut nsegs, (sa + first_off) as u32, (sb + first_off) as u32, (last_off - first_off + 1) as u32);
            }
        }
        rb_end = run.u_b + (rb_end - wr).max(0);
        ra_end = run.u_a + (ra_end - wr).max(0);
    }

    let segs = S.segs_ptr as *mut CertSeg;
    let mut l = 0usize;
    let mut r = nsegs;
    while l + 1 < r {
        r -= 1;
        let tmp = *segs.add(l);
        *segs.add(l) = *segs.add(r);
        *segs.add(r) = tmp;
        l += 1;
    }
    nsegs
}

// ============================================================================
// Step E: Flat Dense-Row Exact Myers + Change Accumulator
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn grow_chgs() {
    let new_cap = S.chg_cap * 2;
    let new_ptr = bump_alloc(new_cap * core::mem::size_of::<Change>(), 16);
    core::ptr::copy_nonoverlapping(S.chg_ptr as *const Change, new_ptr as *mut Change, S.chg_len);
    S.chg_ptr = new_ptr;
    S.chg_cap = new_cap;
}

#[inline(always)]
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
unsafe fn myers_exact_gap(prefix_offset: u32, x0: usize, x1: usize, y0: usize, y1: usize) {
    let ol = (x1 - x0) as i32;
    let nl = (y1 - y0) as i32;
    if ol == 0 { append_change(prefix_offset + x0 as u32, prefix_offset + y0 as u32, 0, nl as u32); return; }
    if nl == 0 { append_change(prefix_offset + x0 as u32, prefix_offset + y0 as u32, ol as u32, 0); return; }

    let ida = (S.ida_ptr as *const u32).add(x0);
    let idb = (S.idb_ptr as *const u32).add(y0);
    let mut x = 0i32;
    while x < ol && x < nl && *ida.add(x as usize) == *idb.add(x as usize) { x += 1; }
    if x >= ol && x >= nl { return; }

    let mut trace = S.myers_ptr as *mut i32;
    *trace = x;

    let max_d = (ol + nl) as usize;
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

        for idx in 0..=d {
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
            while cx < ol && cy < nl && *ida.add(cx as usize) == *idb.add(cy as usize) { cx += 1; cy += 1; }
            *curr_row.add(idx) = cx;
            if cx >= ol && cy >= nl { final_d = d; break; }
        }
        if final_d != 0 { break; }
        row_start += d + 1;
    }

    let mut stack_x = [0u32; 256];
    let mut stack_y = [0u32; 256];
    let mut stack_k = [0u8; 256];
    let saved_heap = S.heap_end;
    let (edits_x, edits_y, edits_k) = if final_d <= 256 {
        (stack_x.as_mut_ptr(), stack_y.as_mut_ptr(), stack_k.as_mut_ptr())
    } else {
        (
            bump_alloc(final_d * 4, 16) as *mut u32,
            bump_alloc(final_d * 4, 16) as *mut u32,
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
            *edits_x.add(ei) = (by_del - 1) as u32;
            *edits_y.add(ei) = (by_del - k) as u32;
            *edits_k.add(ei) = 1;
            ei += 1; k -= 1;
        } else {
            *edits_x.add(ei) = by_ins as u32;
            *edits_y.add(ei) = (by_ins - k - 1) as u32;
            *edits_k.add(ei) = 2;
            ei += 1; k += 1;
        }
        r_start -= d; d -= 1;
    }

    let base_o = prefix_offset + x0 as u32;
    let base_p = prefix_offset + y0 as u32;
    while ei > 0 {
        ei -= 1;
        let ex = base_o + *edits_x.add(ei);
        let ey = base_p + *edits_y.add(ei);
        if *edits_k.add(ei) == 1 { append_change(ex, ey, 1, 0); } else { append_change(ex, ey, 0, 1); }
    }
    if final_d > 256 && S.heap_end == after_tmp { S.heap_end = saved_heap; }
}

// ============================================================================
// Step F: Direct-JSON Emitter (inlined SIMD fast-copy + cold long-line path)
// ============================================================================
#[cold]
#[inline(never)]
unsafe fn emit_escaped_line_slow(out_pos: &mut usize, op: u8, base: *const u8, off: u32, len: usize, no_nl: u32) {
    S.out_pos = *out_pos;
    out_byte(op);
    out_bytes_long(base.add(off as usize), len);
    if no_nl != 0 { out_bytes_long(b"\\n%\\n".as_ptr(), 5); }
    *out_pos = S.out_pos;
}

#[inline(always)]
unsafe fn emit_escaped_line(out_base: *mut u8, out_pos: &mut usize, op: u8, base: *const u8, off: u32, len: usize, no_nl: u32) {
    if len <= 128 {
        if *out_pos >= OUT_FLUSH_AT {
            S.out_pos = *out_pos;
            out_flush();
            *out_pos = 0;
        }
        let dst = out_base.add(*out_pos);
        *dst = op;
        let src = base.add(off as usize);
        let d1 = dst.add(1);
        if len >= 16 {
            let mut i = 0usize;
            while i + 16 <= len {
                v128_store(d1.add(i) as *mut v128, v128_load(src.add(i) as *const v128));
                i += 16;
            }
            if i < len {
                v128_store(d1.add(len - 16) as *mut v128, v128_load(src.add(len - 16) as *const v128));
            }
        } else if len >= 8 {
            core::ptr::write_unaligned(d1 as *mut u64, core::ptr::read_unaligned(src as *const u64));
            core::ptr::write_unaligned(d1.add(len - 8) as *mut u64, core::ptr::read_unaligned(src.add(len - 8) as *const u64));
        } else if len >= 4 {
            core::ptr::write_unaligned(d1 as *mut u32, core::ptr::read_unaligned(src as *const u32));
            core::ptr::write_unaligned(d1.add(len - 4) as *mut u32, core::ptr::read_unaligned(src.add(len - 4) as *const u32));
        } else {
            let mut i = 0usize;
            while i < len { *d1.add(i) = *src.add(i); i += 1; }
        }
        *out_pos += 1 + len;
        if no_nl != 0 {
            let p = out_base.add(*out_pos);
            *p = b'\\'; *p.add(1) = b'n'; *p.add(2) = b'%'; *p.add(3) = b'\\'; *p.add(4) = b'n';
            *out_pos += 5;
        }
    } else {
        emit_escaped_line_slow(out_pos, op, base, off, len, no_nl);
    }
}

#[inline(never)]
unsafe fn emit_patch_escaped_json(total_n: u32, total_m: u32, prefix: u32, mid_n: u32) {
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
    let mut opos = S.out_pos;
    if opos + 128 > OUT_CAP { S.out_pos = opos; out_flush(); opos = 0; }

    let write_lit = |opos: &mut usize, lit: &[u8]| {
        core::ptr::copy_nonoverlapping(lit.as_ptr(), out_base.add(*opos), lit.len());
        *opos += lit.len();
    };

    write_lit(&mut opos, b"\"makefun-diff/1 old=");
    write_u32_local(out_base, &mut opos, total_n);
    write_lit(&mut opos, b" new=");
    write_u32_local(out_base, &mut opos, total_m);
    write_lit(&mut opos, b" hunks=");
    write_u32_local(out_base, &mut opos, hunks);
    write_lit(&mut opos, b" deleted=");
    write_u32_local(out_base, &mut opos, deleted);
    write_lit(&mut opos, b" inserted=");
    write_u32_local(out_base, &mut opos, inserted);
    write_lit(&mut opos, b"\\n");

    let base = S.txt_base as *const u8;
    let ida = S.ida_ptr as *const u32;
    let idb = S.idb_ptr as *const u32;
    let ids = S.id_ptr as *const IdEntry;
    let mid_end_global = prefix + mid_n;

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

        if opos + 64 > OUT_CAP { S.out_pos = opos; out_flush(); opos = 0; }
        write_lit(&mut opos, b"@ ");
        write_u32_local(out_base, &mut opos, old_start + 1);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_local(out_base, &mut opos, old_end - old_start);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_local(out_base, &mut opos, new_start + 1);
        *out_base.add(opos) = b' '; opos += 1;
        write_u32_local(out_base, &mut opos, new_end - new_start);
        write_lit(&mut opos, b"\\n");

        let mut at = old_start;
        while at < first.o {
            let (off, len, no_nl) = if at < prefix {
                let s = S.ctx_pre[(at - (prefix - S.ctx_pre_len as u32)) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else {
                let e = *ids.add(*ida.add((at - prefix) as usize) as usize);
                (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
            };
            emit_escaped_line(out_base, &mut opos, b'=', base, off, len, no_nl);
            at += 1;
        }
        for k in i..=j {
            let c = *chgs.add(k);
            while at < c.o {
                let e = *ids.add(*ida.add((at - prefix) as usize) as usize);
                emit_escaped_line(out_base, &mut opos, b'=', base, e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
                at += 1;
            }
            for d in 0..c.dels {
                let e = *ids.add(*ida.add((c.o + d - prefix) as usize) as usize);
                emit_escaped_line(out_base, &mut opos, b'-', base, e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            for ins in 0..c.ins {
                let e = *ids.add(*idb.add((c.p + ins - prefix) as usize) as usize);
                emit_escaped_line(out_base, &mut opos, b'+', base, e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            at = c.o + c.dels;
        }
        while at < old_end {
            let (off, len, no_nl) = if at >= mid_end_global {
                let s = S.ctx_suf[(at - mid_end_global) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else {
                let e = *ids.add(*ida.add((at - prefix) as usize) as usize);
                (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
            };
            emit_escaped_line(out_base, &mut opos, b'=', base, off, len, no_nl);
            at += 1;
        }
        i = j + 1;
    }

    if opos + 4 > OUT_CAP { S.out_pos = opos; out_flush(); opos = 0; }
    *out_base.add(opos) = b'"';
    S.out_pos = opos + 1;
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
unsafe fn emit_patch_raw(total_n: u32, total_m: u32, prefix: u32, mid_n: u32, json_out: bool) {
    let chgs = S.chg_ptr as *const Change;
    let c_len = S.chg_len;
    let mut hunks = 0u32;
    let mut deleted = 0u32;
    let mut inserted = 0u32;
    for i in 0..c_len {
        let c = *chgs.add(i);
        deleted += c.dels; inserted += c.ins;
        if i == 0 || c.o - ((*chgs.add(i - 1)).o + (*chgs.add(i - 1)).dels) > 6 { hunks += 1; }
    }
    let out_u = |v: u32| {
        if S.out_pos + 16 > OUT_CAP { out_flush(); }
        let mut p = S.out_pos;
        write_u32_local(S.out_ptr as *mut u8, &mut p, v);
        S.out_pos = p;
    };
    let nl: &[u8] = if json_out { b"\\n" } else { b"\n" };
    if json_out { out_byte(b'"'); }
    out_bytes_long(b"makefun-diff/1 old=".as_ptr(), 19); out_u(total_n);
    out_bytes_long(b" new=".as_ptr(), 5); out_u(total_m);
    out_bytes_long(b" hunks=".as_ptr(), 7); out_u(hunks);
    out_bytes_long(b" deleted=".as_ptr(), 9); out_u(deleted);
    out_bytes_long(b" inserted=".as_ptr(), 10); out_u(inserted);
    out_bytes_long(nl.as_ptr(), nl.len());

    let base = S.txt_base as *const u8;
    let ida = S.ida_ptr as *const u32;
    let idb = S.idb_ptr as *const u32;
    let ids = S.id_ptr as *const IdEntry;
    let mid_end_global = prefix + mid_n;

    let emit_s = |op: u8, off: u32, len: usize, no_nl: u32| {
        out_byte(op);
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
        out_byte(b' '); out_u(old_end - old_start);
        out_byte(b' '); out_u(new_start + 1);
        out_byte(b' '); out_u(new_end - new_start);
        out_bytes_long(nl.as_ptr(), nl.len());

        let mut at = old_start;
        for k in i..=j {
            let c = *chgs.add(k);
            while at < c.o {
                let (off, len, no_nl) = if at < prefix {
                    let s = S.ctx_pre[(at - (prefix - S.ctx_pre_len as u32)) as usize];
                    (s.off, s.len as usize, s.no_nl)
                } else if at >= mid_end_global {
                    let s = S.ctx_suf[(at - mid_end_global) as usize];
                    (s.off, s.len as usize, s.no_nl)
                } else {
                    let e = *ids.add(*ida.add((at - prefix) as usize) as usize);
                    (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
                };
                emit_s(b'=', off, len, no_nl);
                at += 1;
            }
            for d in 0..c.dels {
                let e = *ids.add(*ida.add((c.o + d - prefix) as usize) as usize);
                emit_s(b'-', e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            for ins in 0..c.ins {
                let e = *ids.add(*idb.add((c.p + ins - prefix) as usize) as usize);
                emit_s(b'+', e.off, (e.len_nl >> 1) as usize, e.len_nl & 1);
            }
            at = c.o + c.dels;
        }
        while at < old_end {
            let (off, len, no_nl) = if at < prefix {
                let s = S.ctx_pre[(at - (prefix - S.ctx_pre_len as u32)) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else if at >= mid_end_global {
                let s = S.ctx_suf[(at - mid_end_global) as usize];
                (s.off, s.len as usize, s.no_nl)
            } else {
                let e = *ids.add(*ida.add((at - prefix) as usize) as usize);
                (e.off, (e.len_nl >> 1) as usize, e.len_nl & 1)
            };
            emit_s(b'=', off, len, no_nl);
            at += 1;
        }
        i = j + 1;
    }
    if json_out { out_byte(b'"'); }
}

// ============================================================================
// Core solver dispatcher
// ============================================================================
#[inline(never)]
unsafe fn solve_mid_core(prefix: u32, na: usize, nb: usize, mut nruns: usize, total_synced: usize) {
    S.chg_len = 0;
    if na == 0 && nb == 0 { return; }
    if na == 0 { append_change(prefix, prefix, 0, nb as u32); return; }
    if nb == 0 { append_change(prefix, prefix, na as u32, 0); return; }

    if total_synced * 2 < na.min(nb) {
        nruns = rebuild_runs_via_patience_lis(na, nb);
    }

    let nsegs = compute_certified_splits(na, nb, nruns);
    let segs = S.segs_ptr as *const CertSeg;
    let ida = S.ida_ptr as *const u32;
    let idb = S.idb_ptr as *const u32;
    let cnts = S.cnt_ptr as *const u8;

    let mut cur_a = 0usize;
    let mut cur_b = 0usize;

    for idx in 0..=nsegs {
        let (end_a, end_b, keep_len) = if idx < nsegs {
            let sg = *segs.add(idx);
            (sg.a_start as usize, sg.b_start as usize, sg.len as usize)
        } else {
            (na, nb, 0)
        };

        let mut x0 = cur_a;
        let mut y0 = cur_b;
        loop {
            let mut moved = false;
            while x0 < end_a && y0 < end_b && *ida.add(x0) == *idb.add(y0) {
                x0 += 1; y0 += 1; moved = true;
            }
            let da_start = x0;
            while x0 < end_a && (*cnts.add(*ida.add(x0) as usize) & 12) == 0 { x0 += 1; }
            if x0 > da_start {
                append_change(prefix + da_start as u32, prefix + y0 as u32, (x0 - da_start) as u32, 0);
                moved = true;
            }
            let db_start = y0;
            while y0 < end_b && (*cnts.add(*idb.add(y0) as usize) & 3) == 0 { y0 += 1; }
            if y0 > db_start {
                append_change(prefix + x0 as u32, prefix + db_start as u32, 0, (y0 - db_start) as u32);
                moved = true;
            }
            if !moved { break; }
        }

        if x0 < end_a || y0 < end_b {
            let ol = end_a - x0;
            let nl = end_b - y0;
            if ol == 0 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, 0, nl as u32);
            } else if nl == 0 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, ol as u32, 0);
            } else if ol == 1 && nl == 1 {
                append_change(prefix + x0 as u32, prefix + y0 as u32, 1, 1);
            } else {
                myers_exact_gap(prefix, x0, end_a, y0, end_b);
            }
        }
        cur_a = end_a + keep_len;
        cur_b = end_b + keep_len;
    }
}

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
unsafe fn solve_case_unescaped_fallback(old_start: usize, old_end: usize, new_start: usize, new_end: usize) {
    let saved_heap = S.heap_end;
    let raw_cap = (old_end - old_start) + (new_end - new_start) + 128;
    let raw_ptr = bump_alloc(raw_cap, 64);
    let after_raw = S.heap_end;
    let old_raw_len = unescape_json_slice((S.in_ptr + old_start) as *const u8, old_end - old_start, raw_ptr as *mut u8);
    let new_raw_off = (old_raw_len + 64) & !15;
    let new_raw_len = unescape_json_slice((S.in_ptr + new_start) as *const u8, new_end - new_start, (raw_ptr + new_raw_off) as *mut u8);
    core::ptr::write_bytes((raw_ptr + new_raw_off + new_raw_len) as *mut u8, 0, 64);
    S.txt_base = raw_ptr;
    let (prefix, suffix, na, nb, nruns, total_synced) = scan_raw_utf8(0, old_raw_len, new_raw_off, new_raw_off + new_raw_len);
    solve_mid_core(prefix, na, nb, nruns, total_synced);
    emit_patch_raw(prefix + na as u32 + suffix, prefix + nb as u32 + suffix, prefix, na as u32, true);
    if S.heap_end == after_raw { S.heap_end = saved_heap; }
}

// ============================================================================
// Exports: run_stream, alloc_raw, diff_raw
// ============================================================================
#[no_mangle]
pub unsafe extern "C" fn run_stream() {
    init_arena();
    S.in_pos = 0; S.in_end = 0; S.in_eof = false; S.out_pos = 0;

    in_slide_and_fill(2560 * 1024);
    skip_ws();
    if peek_byte() != b'[' { return; }
    S.in_pos += 1;
    out_byte(b'[');

    let mut case_idx = 0u32;
    loop {
        skip_ws();
        let pb = peek_byte();
        if pb == b']' || pb == 0 { break; }
        if case_idx > 0 { out_byte(b','); }
        if S.in_pos > 0 { in_slide_and_fill(2560 * 1024); }

        skip_ws();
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

        S.txt_base = S.in_ptr;
        if let Ok((prefix, suffix, na, nb, nruns, total_synced)) =
            scan_and_block_sync_escaped(old_start, old_end, new_start, new_end)
        {
            solve_mid_core(prefix, na, nb, nruns, total_synced);
            emit_patch_escaped_json(prefix + na as u32 + suffix, prefix + nb as u32 + suffix, prefix, na as u32);
        } else {
            solve_case_unescaped_fallback(old_start, old_end, new_start, new_end);
        }

        case_idx += 1;
        skip_ws();
        if peek_byte() == b',' { S.in_pos += 1; }
    }

    out_byte(b']');
    out_flush();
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
    let (prefix, suffix, na, nb, nruns, total_synced) =
        scan_raw_utf8(0, old_len as usize, new_off as usize, (new_off + new_len) as usize);
    solve_mid_core(prefix, na, nb, nruns, total_synced);
    emit_patch_raw(prefix + na as u32 + suffix, prefix + nb as u32 + suffix, prefix, na as u32, false);
    out_flush();
}
