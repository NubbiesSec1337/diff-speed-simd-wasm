// Multi-target SIMD backend:
// - wasm32: WASM SIMD128
// - aarch64: ARM64 NEON (for local macOS testing & verification)
// - x86_64: baseline SSE2 (`base`) + runtime-dispatched AVX2+BMI1 (`avx2`)

#[cfg(target_arch = "wasm32")]
pub mod base {
    use core::arch::wasm32::*;

    pub type Vec16 = v128;

    #[inline(always)]
    pub unsafe fn v16_zero() -> Vec16 {
        i8x16_splat(0)
    }

    #[inline(always)]
    pub unsafe fn v16_load(p: *const u8) -> Vec16 {
        v128_load(p as *const v128)
    }

    #[inline(always)]
    pub unsafe fn v16_eq(a: Vec16, b: Vec16) -> bool {
        !v128_any_true(v128_xor(a, b))
    }

    #[inline(always)]
    pub unsafe fn eq16(a: *const u8, b: *const u8) -> bool {
        !v128_any_true(v128_xor(v128_load(a as *const v128), v128_load(b as *const v128)))
    }

    #[inline(always)]
    pub unsafe fn eq32_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = v128_xor(v128_load(a as *const v128), v128_load(b as *const v128));
        let x1 = v128_xor(
            v128_load(a.add(len - 16) as *const v128),
            v128_load(b.add(len - 16) as *const v128),
        );
        !v128_any_true(v128_or(x0, x1))
    }

    #[inline(always)]
    pub unsafe fn eq64_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = v128_xor(v128_load(a as *const v128), v128_load(b as *const v128));
        let x1 = v128_xor(v128_load(a.add(16) as *const v128), v128_load(b.add(16) as *const v128));
        let x2 = v128_xor(v128_load(a.add(len - 32) as *const v128), v128_load(b.add(len - 32) as *const v128));
        let x3 = v128_xor(v128_load(a.add(len - 16) as *const v128), v128_load(b.add(len - 16) as *const v128));
        !v128_any_true(v128_or(v128_or(x0, x1), v128_or(x2, x3)))
    }

    #[inline(always)]
    pub unsafe fn eq64(a: *const u8, b: *const u8) -> bool {
        let any = v128_or(
            v128_or(
                v128_xor(v128_load(a as *const v128), v128_load(b as *const v128)),
                v128_xor(v128_load(a.add(16) as *const v128), v128_load(b.add(16) as *const v128)),
            ),
            v128_or(
                v128_xor(v128_load(a.add(32) as *const v128), v128_load(b.add(32) as *const v128)),
                v128_xor(v128_load(a.add(48) as *const v128), v128_load(b.add(48) as *const v128)),
            ),
        );
        !v128_any_true(any)
    }

    #[inline(always)]
    pub unsafe fn bytes_eq_ge16(a: *const u8, b: *const u8, len: usize) -> bool {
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
        true
    }

    #[inline(always)]
    pub unsafe fn quote_mask_64(p: *const u8) -> u64 {
        let q = i8x16_splat(b'"' as i8);
        let eq0 = i8x16_eq(v128_load(p as *const v128), q);
        let eq1 = i8x16_eq(v128_load(p.add(16) as *const v128), q);
        let eq2 = i8x16_eq(v128_load(p.add(32) as *const v128), q);
        let eq3 = i8x16_eq(v128_load(p.add(48) as *const v128), q);
        if !v128_any_true(v128_or(v128_or(eq0, eq1), v128_or(eq2, eq3))) {
            return 0;
        }
        (i8x16_bitmask(eq0) as u64)
            | ((i8x16_bitmask(eq1) as u64) << 16)
            | ((i8x16_bitmask(eq2) as u64) << 32)
            | ((i8x16_bitmask(eq3) as u64) << 48)
    }

    #[inline(always)]
    pub unsafe fn bs_mask_32(p: *const u8) -> u32 {
        let bs = i8x16_splat(b'\\' as i8);
        let v0 = v128_load(p as *const v128);
        let v1 = v128_load(p.add(16) as *const v128);
        (i8x16_bitmask(i8x16_eq(v0, bs)) as u32)
            | ((i8x16_bitmask(i8x16_eq(v1, bs)) as u32) << 16)
    }

    #[inline(always)]
    pub unsafe fn cmp_bs_64(pa: *const u8, pb: *const u8) -> (bool, u64) {
        let bs = i8x16_splat(b'\\' as i8);
        let a0 = v128_load(pa as *const v128);
        let mut d_any = v128_xor(a0, v128_load(pb as *const v128));
        let mut mask = i8x16_bitmask(i8x16_eq(a0, bs)) as u64;
        let a1 = v128_load(pa.add(16) as *const v128);
        d_any = v128_or(d_any, v128_xor(a1, v128_load(pb.add(16) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a1, bs)) as u64) << 16;
        let a2 = v128_load(pa.add(32) as *const v128);
        d_any = v128_or(d_any, v128_xor(a2, v128_load(pb.add(32) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a2, bs)) as u64) << 32;
        let a3 = v128_load(pa.add(48) as *const v128);
        d_any = v128_or(d_any, v128_xor(a3, v128_load(pb.add(48) as *const v128)));
        mask |= (i8x16_bitmask(i8x16_eq(a3, bs)) as u64) << 48;
        (v128_any_true(d_any), mask)
    }

    #[inline(always)]
    pub unsafe fn find_diff_64_impl(pa: *const u8, pb: *const u8) -> usize {
        let zero = i8x16_splat(0);
        let d0 = v128_xor(v128_load(pa as *const v128), v128_load(pb as *const v128));
        if v128_any_true(d0) {
            return (i8x16_bitmask(i8x16_ne(d0, zero)) as u32).trailing_zeros() as usize;
        }
        let d1 = v128_xor(v128_load(pa.add(16) as *const v128), v128_load(pb.add(16) as *const v128));
        if v128_any_true(d1) {
            return 16 + (i8x16_bitmask(i8x16_ne(d1, zero)) as u32).trailing_zeros() as usize;
        }
        let d2 = v128_xor(v128_load(pa.add(32) as *const v128), v128_load(pb.add(32) as *const v128));
        if v128_any_true(d2) {
            return 32 + (i8x16_bitmask(i8x16_ne(d2, zero)) as u32).trailing_zeros() as usize;
        }
        let d3 = v128_xor(v128_load(pa.add(48) as *const v128), v128_load(pb.add(48) as *const v128));
        48 + (i8x16_bitmask(i8x16_ne(d3, zero)) as u32).trailing_zeros() as usize
    }

    #[inline(always)]
    pub unsafe fn copy_wild_64(dst: *mut u8, src: *const u8) {
        v128_store(dst as *mut v128, v128_load(src as *const v128));
        v128_store(dst.add(16) as *mut v128, v128_load(src.add(16) as *const v128));
        v128_store(dst.add(32) as *mut v128, v128_load(src.add(32) as *const v128));
        v128_store(dst.add(48) as *mut v128, v128_load(src.add(48) as *const v128));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_128(dst: *mut u8, src: *const u8) {
        copy_wild_64(dst, src);
        copy_wild_64(dst.add(64), src.add(64));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_loop(dst: *mut u8, src: *const u8, len: usize) {
        let mut i = 0usize;
        while i < len {
            v128_store(dst.add(i) as *mut v128, v128_load(src.add(i) as *const v128));
            i += 16;
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod base {
    use core::arch::aarch64::*;

    pub type Vec16 = uint8x16_t;

    #[inline(always)]
    unsafe fn any_true(v: uint8x16_t) -> bool {
        vmaxvq_u32(vreinterpretq_u32_u8(v)) != 0
    }

    #[inline(always)]
    unsafe fn movemask(v: uint8x16_t) -> u16 {
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let masked = vandq_u8(v, vld1q_u8(BITS.as_ptr()));
        let lo = vaddv_u8(vget_low_u8(masked)) as u16;
        let hi = vaddv_u8(vget_high_u8(masked)) as u16;
        lo | (hi << 8)
    }

    #[inline(always)]
    pub unsafe fn v16_zero() -> Vec16 {
        vdupq_n_u8(0)
    }

    #[inline(always)]
    pub unsafe fn v16_load(p: *const u8) -> Vec16 {
        vld1q_u8(p)
    }

    #[inline(always)]
    pub unsafe fn v16_eq(a: Vec16, b: Vec16) -> bool {
        !any_true(veorq_u8(a, b))
    }

    #[inline(always)]
    pub unsafe fn eq16(a: *const u8, b: *const u8) -> bool {
        !any_true(veorq_u8(vld1q_u8(a), vld1q_u8(b)))
    }

    #[inline(always)]
    pub unsafe fn eq32_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = veorq_u8(vld1q_u8(a), vld1q_u8(b));
        let x1 = veorq_u8(vld1q_u8(a.add(len - 16)), vld1q_u8(b.add(len - 16)));
        !any_true(vorrq_u8(x0, x1))
    }

    #[inline(always)]
    pub unsafe fn eq64_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = veorq_u8(vld1q_u8(a), vld1q_u8(b));
        let x1 = veorq_u8(vld1q_u8(a.add(16)), vld1q_u8(b.add(16)));
        let x2 = veorq_u8(vld1q_u8(a.add(len - 32)), vld1q_u8(b.add(len - 32)));
        let x3 = veorq_u8(vld1q_u8(a.add(len - 16)), vld1q_u8(b.add(len - 16)));
        !any_true(vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)))
    }

    #[inline(always)]
    pub unsafe fn eq64(a: *const u8, b: *const u8) -> bool {
        let any = vorrq_u8(
            vorrq_u8(
                veorq_u8(vld1q_u8(a), vld1q_u8(b)),
                veorq_u8(vld1q_u8(a.add(16)), vld1q_u8(b.add(16))),
            ),
            vorrq_u8(
                veorq_u8(vld1q_u8(a.add(32)), vld1q_u8(b.add(32))),
                veorq_u8(vld1q_u8(a.add(48)), vld1q_u8(b.add(48))),
            ),
        );
        !any_true(any)
    }

    #[inline(always)]
    pub unsafe fn bytes_eq_ge16(a: *const u8, b: *const u8, len: usize) -> bool {
        let mut i = 0usize;
        while i + 16 <= len {
            if any_true(veorq_u8(vld1q_u8(a.add(i)), vld1q_u8(b.add(i)))) {
                return false;
            }
            i += 16;
        }
        if i < len && any_true(veorq_u8(vld1q_u8(a.add(len - 16)), vld1q_u8(b.add(len - 16)))) {
            return false;
        }
        true
    }

    #[inline(always)]
    pub unsafe fn quote_mask_64(p: *const u8) -> u64 {
        let q = vdupq_n_u8(b'"');
        let eq0 = vceqq_u8(vld1q_u8(p), q);
        let eq1 = vceqq_u8(vld1q_u8(p.add(16)), q);
        let eq2 = vceqq_u8(vld1q_u8(p.add(32)), q);
        let eq3 = vceqq_u8(vld1q_u8(p.add(48)), q);
        if !any_true(vorrq_u8(vorrq_u8(eq0, eq1), vorrq_u8(eq2, eq3))) {
            return 0;
        }
        (movemask(eq0) as u64)
            | ((movemask(eq1) as u64) << 16)
            | ((movemask(eq2) as u64) << 32)
            | ((movemask(eq3) as u64) << 48)
    }

    #[inline(always)]
    pub unsafe fn bs_mask_32(p: *const u8) -> u32 {
        let bs = vdupq_n_u8(b'\\');
        let e0 = vceqq_u8(vld1q_u8(p), bs);
        let e1 = vceqq_u8(vld1q_u8(p.add(16)), bs);
        (movemask(e0) as u32) | ((movemask(e1) as u32) << 16)
    }

    #[inline(always)]
    pub unsafe fn cmp_bs_64(pa: *const u8, pb: *const u8) -> (bool, u64) {
        let bs = vdupq_n_u8(b'\\');
        let a0 = vld1q_u8(pa);
        let mut d_any = veorq_u8(a0, vld1q_u8(pb));
        let mut mask = movemask(vceqq_u8(a0, bs)) as u64;
        let a1 = vld1q_u8(pa.add(16));
        d_any = vorrq_u8(d_any, veorq_u8(a1, vld1q_u8(pb.add(16))));
        mask |= (movemask(vceqq_u8(a1, bs)) as u64) << 16;
        let a2 = vld1q_u8(pa.add(32));
        d_any = vorrq_u8(d_any, veorq_u8(a2, vld1q_u8(pb.add(32))));
        mask |= (movemask(vceqq_u8(a2, bs)) as u64) << 32;
        let a3 = vld1q_u8(pa.add(48));
        d_any = vorrq_u8(d_any, veorq_u8(a3, vld1q_u8(pb.add(48))));
        mask |= (movemask(vceqq_u8(a3, bs)) as u64) << 48;
        (any_true(d_any), mask)
    }

    #[inline(always)]
    pub unsafe fn find_diff_64_impl(pa: *const u8, pb: *const u8) -> usize {
        let d0 = vmvnq_u8(vceqq_u8(vld1q_u8(pa), vld1q_u8(pb)));
        if any_true(d0) {
            return (movemask(d0) as u32).trailing_zeros() as usize;
        }
        let d1 = vmvnq_u8(vceqq_u8(vld1q_u8(pa.add(16)), vld1q_u8(pb.add(16))));
        if any_true(d1) {
            return 16 + (movemask(d1) as u32).trailing_zeros() as usize;
        }
        let d2 = vmvnq_u8(vceqq_u8(vld1q_u8(pa.add(32)), vld1q_u8(pb.add(32))));
        if any_true(d2) {
            return 32 + (movemask(d2) as u32).trailing_zeros() as usize;
        }
        let d3 = vmvnq_u8(vceqq_u8(vld1q_u8(pa.add(48)), vld1q_u8(pb.add(48))));
        48 + (movemask(d3) as u32).trailing_zeros() as usize
    }

    #[inline(always)]
    pub unsafe fn copy_wild_64(dst: *mut u8, src: *const u8) {
        vst1q_u8(dst, vld1q_u8(src));
        vst1q_u8(dst.add(16), vld1q_u8(src.add(16)));
        vst1q_u8(dst.add(32), vld1q_u8(src.add(32)));
        vst1q_u8(dst.add(48), vld1q_u8(src.add(48)));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_128(dst: *mut u8, src: *const u8) {
        copy_wild_64(dst, src);
        copy_wild_64(dst.add(64), src.add(64));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_loop(dst: *mut u8, src: *const u8, len: usize) {
        let mut i = 0usize;
        while i < len {
            vst1q_u8(dst.add(i), vld1q_u8(src.add(i)));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn has_avx2_bmi1() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

    #[target_feature(enable = "xsave")]
    unsafe fn xgetbv0() -> u64 {
        _xgetbv(0)
    }

    let max_leaf = __cpuid(0).eax;
    if max_leaf < 7 {
        return false;
    }
    let l1 = __cpuid(1);
    // OSXSAVE (bit 27) & AVX (bit 28)
    if (l1.ecx & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)) {
        return false;
    }
    // OS saves XMM (bit 1) & YMM (bit 2)
    if (xgetbv0() & 0x6) != 0x6 {
        return false;
    }
    let l7 = __cpuid_count(7, 0);
    // BMI1 (bit 3) & AVX2 (bit 5)
    (l7.ebx & ((1 << 3) | (1 << 5))) == ((1 << 3) | (1 << 5))
}

#[cfg(target_arch = "x86_64")]
pub mod base {
    use core::arch::x86_64::*;

    pub type Vec16 = __m128i;

    #[inline(always)]
    unsafe fn any_nz(v: __m128i) -> bool {
        _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0xFFFF
    }

    #[inline(always)]
    pub unsafe fn v16_zero() -> Vec16 {
        _mm_setzero_si128()
    }

    #[inline(always)]
    pub unsafe fn v16_load(p: *const u8) -> Vec16 {
        _mm_loadu_si128(p as *const __m128i)
    }

    #[inline(always)]
    pub unsafe fn v16_eq(a: Vec16, b: Vec16) -> bool {
        _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) == 0xFFFF
    }

    #[inline(always)]
    pub unsafe fn eq16(a: *const u8, b: *const u8) -> bool {
        let va = _mm_loadu_si128(a as *const __m128i);
        let vb = _mm_loadu_si128(b as *const __m128i);
        _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) == 0xFFFF
    }

    #[inline(always)]
    pub unsafe fn eq32_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = _mm_xor_si128(_mm_loadu_si128(a as *const __m128i), _mm_loadu_si128(b as *const __m128i));
        let x1 = _mm_xor_si128(
            _mm_loadu_si128(a.add(len - 16) as *const __m128i),
            _mm_loadu_si128(b.add(len - 16) as *const __m128i),
        );
        !any_nz(_mm_or_si128(x0, x1))
    }

    #[inline(always)]
    pub unsafe fn eq64_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = _mm_xor_si128(_mm_loadu_si128(a as *const __m128i), _mm_loadu_si128(b as *const __m128i));
        let x1 = _mm_xor_si128(_mm_loadu_si128(a.add(16) as *const __m128i), _mm_loadu_si128(b.add(16) as *const __m128i));
        let x2 = _mm_xor_si128(_mm_loadu_si128(a.add(len - 32) as *const __m128i), _mm_loadu_si128(b.add(len - 32) as *const __m128i));
        let x3 = _mm_xor_si128(_mm_loadu_si128(a.add(len - 16) as *const __m128i), _mm_loadu_si128(b.add(len - 16) as *const __m128i));
        !any_nz(_mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3)))
    }

    #[inline(always)]
    pub unsafe fn eq64(a: *const u8, b: *const u8) -> bool {
        let x0 = _mm_xor_si128(_mm_loadu_si128(a as *const __m128i), _mm_loadu_si128(b as *const __m128i));
        let x1 = _mm_xor_si128(_mm_loadu_si128(a.add(16) as *const __m128i), _mm_loadu_si128(b.add(16) as *const __m128i));
        let x2 = _mm_xor_si128(_mm_loadu_si128(a.add(32) as *const __m128i), _mm_loadu_si128(b.add(32) as *const __m128i));
        let x3 = _mm_xor_si128(_mm_loadu_si128(a.add(48) as *const __m128i), _mm_loadu_si128(b.add(48) as *const __m128i));
        !any_nz(_mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3)))
    }

    #[inline(always)]
    pub unsafe fn bytes_eq_ge16(a: *const u8, b: *const u8, len: usize) -> bool {
        let mut i = 0usize;
        while i + 16 <= len {
            if !eq16(a.add(i), b.add(i)) {
                return false;
            }
            i += 16;
        }
        if i < len && !eq16(a.add(len - 16), b.add(len - 16)) {
            return false;
        }
        true
    }

    #[inline(always)]
    pub unsafe fn quote_mask_64(p: *const u8) -> u64 {
        let q = _mm_set1_epi8(b'"' as i8);
        let eq0 = _mm_cmpeq_epi8(_mm_loadu_si128(p as *const __m128i), q);
        let eq1 = _mm_cmpeq_epi8(_mm_loadu_si128(p.add(16) as *const __m128i), q);
        let eq2 = _mm_cmpeq_epi8(_mm_loadu_si128(p.add(32) as *const __m128i), q);
        let eq3 = _mm_cmpeq_epi8(_mm_loadu_si128(p.add(48) as *const __m128i), q);
        let m0 = _mm_movemask_epi8(eq0) as u64;
        let m1 = _mm_movemask_epi8(eq1) as u64;
        let m2 = _mm_movemask_epi8(eq2) as u64;
        let m3 = _mm_movemask_epi8(eq3) as u64;
        m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
    }

    #[inline(always)]
    pub unsafe fn bs_mask_32(p: *const u8) -> u32 {
        let bs = _mm_set1_epi8(b'\\' as i8);
        let m0 = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(p as *const __m128i), bs)) as u32;
        let m1 = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(p.add(16) as *const __m128i), bs)) as u32;
        m0 | (m1 << 16)
    }

    #[inline(always)]
    pub unsafe fn cmp_bs_64(pa: *const u8, pb: *const u8) -> (bool, u64) {
        let bs = _mm_set1_epi8(b'\\' as i8);
        let a0 = _mm_loadu_si128(pa as *const __m128i);
        let mut d_any = _mm_xor_si128(a0, _mm_loadu_si128(pb as *const __m128i));
        let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(a0, bs)) as u64;
        let a1 = _mm_loadu_si128(pa.add(16) as *const __m128i);
        d_any = _mm_or_si128(d_any, _mm_xor_si128(a1, _mm_loadu_si128(pb.add(16) as *const __m128i)));
        mask |= (_mm_movemask_epi8(_mm_cmpeq_epi8(a1, bs)) as u64) << 16;
        let a2 = _mm_loadu_si128(pa.add(32) as *const __m128i);
        d_any = _mm_or_si128(d_any, _mm_xor_si128(a2, _mm_loadu_si128(pb.add(32) as *const __m128i)));
        mask |= (_mm_movemask_epi8(_mm_cmpeq_epi8(a2, bs)) as u64) << 32;
        let a3 = _mm_loadu_si128(pa.add(48) as *const __m128i);
        d_any = _mm_or_si128(d_any, _mm_xor_si128(a3, _mm_loadu_si128(pb.add(48) as *const __m128i)));
        mask |= (_mm_movemask_epi8(_mm_cmpeq_epi8(a3, bs)) as u64) << 48;
        (any_nz(d_any), mask)
    }

    #[inline(always)]
    pub unsafe fn find_diff_64_impl(pa: *const u8, pb: *const u8) -> usize {
        let m0 = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(pa as *const __m128i),
            _mm_loadu_si128(pb as *const __m128i),
        )) as u32)) & 0xFFFF;
        if m0 != 0 {
            return m0.trailing_zeros() as usize;
        }
        let m1 = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(pa.add(16) as *const __m128i),
            _mm_loadu_si128(pb.add(16) as *const __m128i),
        )) as u32)) & 0xFFFF;
        if m1 != 0 {
            return 16 + m1.trailing_zeros() as usize;
        }
        let m2 = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(pa.add(32) as *const __m128i),
            _mm_loadu_si128(pb.add(32) as *const __m128i),
        )) as u32)) & 0xFFFF;
        if m2 != 0 {
            return 32 + m2.trailing_zeros() as usize;
        }
        let m3 = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(pa.add(48) as *const __m128i),
            _mm_loadu_si128(pb.add(48) as *const __m128i),
        )) as u32)) & 0xFFFF;
        48 + m3.trailing_zeros() as usize
    }

    #[inline(always)]
    pub unsafe fn copy_wild_64(dst: *mut u8, src: *const u8) {
        _mm_storeu_si128(dst as *mut __m128i, _mm_loadu_si128(src as *const __m128i));
        _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm_loadu_si128(src.add(16) as *const __m128i));
        _mm_storeu_si128(dst.add(32) as *mut __m128i, _mm_loadu_si128(src.add(32) as *const __m128i));
        _mm_storeu_si128(dst.add(48) as *mut __m128i, _mm_loadu_si128(src.add(48) as *const __m128i));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_128(dst: *mut u8, src: *const u8) {
        copy_wild_64(dst, src);
        copy_wild_64(dst.add(64), src.add(64));
    }

    #[inline(always)]
    pub unsafe fn copy_wild_loop(dst: *mut u8, src: *const u8, len: usize) {
        let mut i = 0usize;
        while i < len {
            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm_loadu_si128(src.add(i) as *const __m128i));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use core::arch::x86_64::*;

    pub type Vec16 = __m128i;

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn v16_zero() -> Vec16 {
        _mm_setzero_si128()
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn v16_load(p: *const u8) -> Vec16 {
        _mm_loadu_si128(p as *const __m128i)
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn v16_eq(a: Vec16, b: Vec16) -> bool {
        let d = _mm_xor_si128(a, b);
        _mm_testz_si128(d, d) != 0
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn eq16(a: *const u8, b: *const u8) -> bool {
        let d = _mm_xor_si128(
            _mm_loadu_si128(a as *const __m128i),
            _mm_loadu_si128(b as *const __m128i),
        );
        _mm_testz_si128(d, d) != 0
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn eq32_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = _mm_xor_si128(_mm_loadu_si128(a as *const __m128i), _mm_loadu_si128(b as *const __m128i));
        let x1 = _mm_xor_si128(
            _mm_loadu_si128(a.add(len - 16) as *const __m128i),
            _mm_loadu_si128(b.add(len - 16) as *const __m128i),
        );
        let any = _mm_or_si128(x0, x1);
        _mm_testz_si128(any, any) != 0
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn eq64_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
        let x0 = _mm256_xor_si256(
            _mm256_loadu_si256(a as *const __m256i),
            _mm256_loadu_si256(b as *const __m256i),
        );
        let x1 = _mm256_xor_si256(
            _mm256_loadu_si256(a.add(len - 32) as *const __m256i),
            _mm256_loadu_si256(b.add(len - 32) as *const __m256i),
        );
        let any = _mm256_or_si256(x0, x1);
        _mm256_testz_si256(any, any) != 0
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn eq64(a: *const u8, b: *const u8) -> bool {
        let x0 = _mm256_xor_si256(
            _mm256_loadu_si256(a as *const __m256i),
            _mm256_loadu_si256(b as *const __m256i),
        );
        let x1 = _mm256_xor_si256(
            _mm256_loadu_si256(a.add(32) as *const __m256i),
            _mm256_loadu_si256(b.add(32) as *const __m256i),
        );
        let any = _mm256_or_si256(x0, x1);
        _mm256_testz_si256(any, any) != 0
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn bytes_eq_ge16(a: *const u8, b: *const u8, len: usize) -> bool {
        if len >= 32 {
            let mut i = 0usize;
            while i + 32 <= len {
                let d = _mm256_xor_si256(
                    _mm256_loadu_si256(a.add(i) as *const __m256i),
                    _mm256_loadu_si256(b.add(i) as *const __m256i),
                );
                if _mm256_testz_si256(d, d) == 0 {
                    return false;
                }
                i += 32;
            }
            if i < len {
                let d = _mm256_xor_si256(
                    _mm256_loadu_si256(a.add(len - 32) as *const __m256i),
                    _mm256_loadu_si256(b.add(len - 32) as *const __m256i),
                );
                return _mm256_testz_si256(d, d) != 0;
            }
            return true;
        }
        eq32_overlap(a, b, len)
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn quote_mask_64(p: *const u8) -> u64 {
        let q = _mm256_set1_epi8(b'"' as i8);
        let eq0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p as *const __m256i), q);
        let eq1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32) as *const __m256i), q);
        let any = _mm256_or_si256(eq0, eq1);
        if _mm256_testz_si256(any, any) != 0 {
            return 0;
        }
        let m0 = (_mm256_movemask_epi8(eq0) as u32) as u64;
        let m1 = (_mm256_movemask_epi8(eq1) as u32) as u64;
        m0 | (m1 << 32)
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn bs_mask_32(p: *const u8) -> u32 {
        let bs = _mm256_set1_epi8(b'\\' as i8);
        let v = _mm256_loadu_si256(p as *const __m256i);
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, bs)) as u32
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn cmp_bs_64(pa: *const u8, pb: *const u8) -> (bool, u64) {
        let bs = _mm256_set1_epi8(b'\\' as i8);
        let a0 = _mm256_loadu_si256(pa as *const __m256i);
        let d0 = _mm256_xor_si256(a0, _mm256_loadu_si256(pb as *const __m256i));
        let m0 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, bs)) as u32) as u64;
        let a1 = _mm256_loadu_si256(pa.add(32) as *const __m256i);
        let d1 = _mm256_xor_si256(a1, _mm256_loadu_si256(pb.add(32) as *const __m256i));
        let m1 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, bs)) as u32) as u64;
        let d_any = _mm256_or_si256(d0, d1);
        (_mm256_testz_si256(d_any, d_any) == 0, m0 | (m1 << 32))
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn find_diff_64_impl(pa: *const u8, pb: *const u8) -> usize {
        let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(pa as *const __m256i),
            _mm256_loadu_si256(pb as *const __m256i),
        )) as u32);
        if m0 != 0 {
            return m0.trailing_zeros() as usize;
        }
        let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(pa.add(32) as *const __m256i),
            _mm256_loadu_si256(pb.add(32) as *const __m256i),
        )) as u32);
        32 + (m1.trailing_zeros() as usize)
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn copy_wild_64(dst: *mut u8, src: *const u8) {
        _mm256_storeu_si256(dst as *mut __m256i, _mm256_loadu_si256(src as *const __m256i));
        _mm256_storeu_si256(dst.add(32) as *mut __m256i, _mm256_loadu_si256(src.add(32) as *const __m256i));
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn copy_wild_128(dst: *mut u8, src: *const u8) {
        _mm256_storeu_si256(dst as *mut __m256i, _mm256_loadu_si256(src as *const __m256i));
        _mm256_storeu_si256(dst.add(32) as *mut __m256i, _mm256_loadu_si256(src.add(32) as *const __m256i));
        _mm256_storeu_si256(dst.add(64) as *mut __m256i, _mm256_loadu_si256(src.add(64) as *const __m256i));
        _mm256_storeu_si256(dst.add(96) as *mut __m256i, _mm256_loadu_si256(src.add(96) as *const __m256i));
    }

    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    pub unsafe fn copy_wild_loop(dst: *mut u8, src: *const u8, len: usize) {
        let mut i = 0usize;
        while i < len {
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_loadu_si256(src.add(i) as *const __m256i));
            i += 32;
        }
    }
}
