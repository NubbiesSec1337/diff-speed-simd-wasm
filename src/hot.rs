// Hot SIMD pipeline included into:
// - `hot_base` (uses `simd::base`: WASM SIMD128 / ARM64 NEON / x86_64 SSE2)
// - `hot_avx2` on x86_64 (uses `simd::avx2` + `#[target_feature(enable = "avx2,bmi1")]`)

hot_fn! {
    #[inline(never)]
    pub unsafe fn scan_json_string_end(start: usize) -> usize {
        let mut p = start;
        loop {
            let base = S.in_ptr as *const u8;
            let end = S.in_end;
            while p + 64 <= end {
                let mut mask = simd_impl::quote_mask_64(base.add(p));
                if mask == 0 {
                    p += 64;
                    continue;
                }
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
}

hot_fn! {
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
}

hot_fn! {
    #[inline(never)]
    pub unsafe fn bytes_eq(a: *const u8, b: *const u8, len: usize) -> bool {
        if len >= 16 {
            return simd_impl::bytes_eq_ge16(a, b, len);
        }
        if len >= 8 {
            return core::ptr::read_unaligned(a as *const u64) == core::ptr::read_unaligned(b as *const u64)
                && core::ptr::read_unaligned(a.add(len - 8) as *const u64)
                    == core::ptr::read_unaligned(b.add(len - 8) as *const u64);
        }
        let mut i = 0usize;
        while i < len {
            if *a.add(i) != *b.add(i) {
                return false;
            }
            i += 1;
        }
        true
    }
}

// `eq_fast` is only called on slices inside `S.txt_base` (which has 256B trailing padding)
hot_fn! {
    #[inline]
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
            return simd_impl::eq32_overlap(a, b, len);
        }
        if len <= 64 {
            return simd_impl::eq64_overlap(a, b, len);
        }
        simd_impl::bytes_eq_ge16(a, b, len)
    }
}

hot_fn! {
    #[inline]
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
}

hot_fn! {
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
}

hot_fn! {
    #[inline]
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
}

hot_fn! {
    #[inline(never)]
    unsafe fn next_line_end_fast(base: *const u8, p: usize, end: usize) -> Result<usize, ()> {
        let mut cur = p;
        while cur + 32 <= end {
            let mut m = simd_impl::bs_mask_32(base.add(cur));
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
}

hot_fn! {
    #[inline(never)]
    unsafe fn sync_hit_16(base: *const u8, pa: usize, a_end: usize, pb: usize, b_end: usize) -> bool {
        if pa + 16 <= a_end && pb + 16 <= b_end {
            return simd_impl::eq16(base.add(pa), base.add(pb));
        }
        let ra = a_end - pa;
        let rb = b_end - pb;
        ra == rb && ra > 0 && bytes_eq(base.add(pa), base.add(pb), ra)
    }
}

hot_fn! {
    #[inline(never)]
    unsafe fn find_diff_64(base: *const u8, sa: usize, sb: usize) -> usize {
        simd_impl::find_diff_64_impl(base.add(sa), base.add(sb))
    }
}

hot_fn! {
    #[inline(never)]
    unsafe fn trim_outer_lcp_lcs_escaped(
        a_off: usize,
        a_end: usize,
        b_off: usize,
        b_end: usize,
    ) -> Result<(u32, u32, usize, usize, usize, usize), ()> {
        let base = S.txt_base as *const u8;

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
            let (any_diff, mut mask) = simd_impl::cmp_bs_64(base.add(pa), base.add(pb));
            let mut limit = 64usize;
            if any_diff {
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
            if simd_impl::eq64(base.add(ea - 64), base.add(eb - 64)) {
                ea -= 64;
                eb -= 64;
                continue;
            }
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
}

hot_fn! {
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

        let has_b0 = b0 + 16 <= mid_b_end;
        let has_a0 = a0 + 16 <= mid_a_end;
        let has_b1 = cnt_b >= 1 && b1 + 16 <= mid_b_end;
        let has_a1 = cnt_a >= 1 && a1 + 16 <= mid_a_end;
        let vb0 = if has_b0 { simd_impl::v16_load(base.add(b0)) } else { simd_impl::v16_zero() };
        let va0 = if has_a0 { simd_impl::v16_load(base.add(a0)) } else { simd_impl::v16_zero() };
        let vb1 = if has_b1 { simd_impl::v16_load(base.add(b1)) } else { simd_impl::v16_zero() };
        let va1 = if has_a1 { simd_impl::v16_load(base.add(a1)) } else { simd_impl::v16_zero() };

        for step in 4..=36 {
            if cnt_a < step && pa < mid_a_end {
                let ne = next_line_end_fast(base, pa, mid_a_end)?;
                cnt_a += 1; *wa.add(cnt_a) = ne; pa = ne;
                if pa + 16 <= mid_a_end {
                    let va = simd_impl::v16_load(base.add(pa));
                    if has_b0 && simd_impl::v16_eq(va, vb0) { best_da = cnt_a; best_db = 0; found = true; break; }
                    if has_b1 && simd_impl::v16_eq(va, vb1) { best_da = cnt_a; best_db = 1; found = true; break; }
                } else if pa < mid_a_end && sync_hit_16(base, pa, mid_a_end, b0, mid_b_end) {
                    best_da = cnt_a; best_db = 0; found = true; break;
                }
            }
            if cnt_b < step && pb < mid_b_end {
                let ne = next_line_end_fast(base, pb, mid_b_end)?;
                cnt_b += 1; *wb.add(cnt_b) = ne; pb = ne;
                if pb + 16 <= mid_b_end {
                    let vb = simd_impl::v16_load(base.add(pb));
                    if has_a0 && simd_impl::v16_eq(vb, va0) { best_da = 0; best_db = cnt_b; found = true; break; }
                    if has_a1 && simd_impl::v16_eq(vb, va1) { best_da = 1; best_db = cnt_b; found = true; break; }
                } else if pb < mid_b_end && sync_hit_16(base, a0, mid_a_end, pb, mid_b_end) {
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
}

hot_fn! {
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
            let va0 = simd_impl::v16_load(base.add(ca));
            let vb0 = simd_impl::v16_load(base.add(cb));
            let va1 = simd_impl::v16_load(base.add(a1));
            let vb1 = simd_impl::v16_load(base.add(b1));

            if simd_impl::v16_eq(va1, vb1) {
                da = 1; db = 1;
            } else if simd_impl::v16_eq(va1, vb0) {
                da = 1;
            } else if simd_impl::v16_eq(va0, vb1) {
                db = 1;
            } else {
                a2 = next_line_end_fast(base, a1, mid_a_end)?;
                b2 = next_line_end_fast(base, b1, mid_b_end)?;
                if a2 + 16 <= mid_a_end && b2 + 16 <= mid_b_end {
                    let va2 = simd_impl::v16_load(base.add(a2));
                    let vb2 = simd_impl::v16_load(base.add(b2));
                    if simd_impl::v16_eq(va1, vb2) {
                        da = 1; db = 2;
                    } else if simd_impl::v16_eq(va2, vb0) {
                        da = 2;
                    } else if simd_impl::v16_eq(va0, vb2) {
                        db = 2;
                    } else if simd_impl::v16_eq(va2, vb1) {
                        da = 2; db = 1;
                    } else if simd_impl::v16_eq(va2, vb2) {
                        da = 2; db = 2;
                    } else {
                        a3 = next_line_end_fast(base, a2, mid_a_end)?;
                        b3 = next_line_end_fast(base, b2, mid_b_end)?;
                        if a3 + 16 <= mid_a_end && b3 + 16 <= mid_b_end {
                            let va3 = simd_impl::v16_load(base.add(a3));
                            let vb3 = simd_impl::v16_load(base.add(b3));
                            if simd_impl::v16_eq(va3, vb0) {
                                da = 3;
                            } else if simd_impl::v16_eq(va0, vb3) {
                                db = 3;
                            } else if simd_impl::v16_eq(va1, vb3) {
                                da = 1; db = 3;
                            } else if simd_impl::v16_eq(va3, vb1) {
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
            if a1 > ca && b1 > cb && a1 < mid_a_end && b1 < mid_b_end && sync_hit_16(base, a1, mid_a_end, b1, mid_b_end) {
                da = 1; db = 1;
            } else if a1 > ca && a1 < mid_a_end && cb < mid_b_end && sync_hit_16(base, a1, mid_a_end, cb, mid_b_end) {
                da = 1;
            } else if b1 > cb && ca < mid_a_end && b1 < mid_b_end && sync_hit_16(base, ca, mid_a_end, b1, mid_b_end) {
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
}

hot_fn! {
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

                    let (any_diff, mut bs_mask) = simd_impl::cmp_bs_64(base.add(sa), base.add(sb));
                    let mut limit = 64usize;
                    if any_diff {
                        limit = find_diff_64(base, sa, sb);
                        diverged = true;
                        bs_mask &= (1u64 << limit) - 1;
                    }
                    if skip_bs {
                        bs_mask &= !1u64;
                        skip_bs = false;
                    }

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
}

hot_fn! {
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
            simd_impl::copy_wild_64(d1, src);
            *opos += 1 + len;
        } else if len <= 128 {
            simd_impl::copy_wild_128(d1, src);
            *opos += 1 + len;
        } else if len <= 1024 {
            simd_impl::copy_wild_loop(d1, src, len);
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
}

hot_fn! {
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
}

hot_fn! {
    #[inline(never)]
    pub unsafe fn run_stream_impl() {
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
                let kp = (S.in_ptr + ks) as *const u8;
                let is_input = (ke - ks) == 5
                    && *kp == b'i' && *kp.add(1) == b'n' && *kp.add(2) == b'p' && *kp.add(3) == b'u' && *kp.add(4) == b't';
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
                        let ikp = (S.in_ptr + iks) as *const u8;
                        let is_old = iklen == 3 && *ikp == b'o' && *ikp.add(1) == b'l' && *ikp.add(2) == b'd';
                        let is_new = iklen == 3 && *ikp == b'n' && *ikp.add(1) == b'e' && *ikp.add(2) == b'w';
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
}
