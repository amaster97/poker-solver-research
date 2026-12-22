//! Discounting, regret matching and accumulation on contiguous rows.
//! The scalar implementation also gives a reference for the native kernels.
#![allow(clippy::needless_range_loop)]
#[allow(dead_code)]
#[inline]
pub fn discount_regrets_scalar(regrets: &mut [f64], pos_scale: f64, neg_scale: f64) {
    for r in regrets.iter_mut() {
        if *r > 0.0 {
            *r *= pos_scale;
        } else if *r < 0.0 {
            *r *= neg_scale;
        }
    }
}

/// Scalar version of [`discount_strategy_sum`].
#[allow(dead_code)]
#[inline]
pub fn discount_strategy_sum_scalar(strategy: &mut [f64], strat_scale: f64) {
    for s in strategy.iter_mut() {
        *s *= strat_scale;
    }
}
#[allow(dead_code)]
#[inline]
pub fn update_strategy_sum_scalar(strategy_sum: &mut [f64], strategy: &[f64], own_reach: f64) {
    debug_assert_eq!(strategy_sum.len(), strategy.len());
    for i in 0..strategy_sum.len() {
        strategy_sum[i] += own_reach * strategy[i];
    }
}
#[allow(dead_code)]
#[inline]
pub fn update_regret_sum_vector_scalar(
    regret: &mut [f64],
    action_value: &[f64],
    node_value: &[f64],
    hand_count: usize,
    action_count: usize,
) {
    debug_assert_eq!(regret.len(), hand_count * action_count);
    debug_assert_eq!(action_value.len(), action_count * hand_count);
    debug_assert_eq!(node_value.len(), hand_count);
    for h in 0..hand_count {
        let offset = h * action_count;
        let base = node_value[h];
        for a in 0..action_count {
            let delta = action_value[a * hand_count + h] - base;
            regret[offset + a] += delta;
        }
    }
}
#[allow(dead_code)]
#[inline]
pub fn compute_strategy_row_scalar(regrets: &[f64], out: &mut [f64]) {
    debug_assert_eq!(regrets.len(), out.len());
    let mut normalizing = 0.0_f64;
    for a in 0..regrets.len() {
        let r = regrets[a];
        if r > 0.0 {
            normalizing += r;
        }
    }
    if normalizing > 0.0 {
        for a in 0..regrets.len() {
            let r = regrets[a];
            out[a] = if r > 0.0 { r / normalizing } else { 0.0 };
        }
    } else {
        let prob = 1.0 / (regrets.len() as f64);
        for a in 0..regrets.len() {
            out[a] = prob;
        }
    }
}
#[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
mod neon {
    use core::arch::aarch64::*;
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn discount_regrets_neon(regrets: &mut [f64], pos_scale: f64, neg_scale: f64) {
        let n = regrets.len();
        let pos = vdupq_n_f64(pos_scale);
        let neg = vdupq_n_f64(neg_scale);
        let zero = vdupq_n_f64(0.0);
        let mut i = 0usize;
        while i + 2 <= n {
            let v = vld1q_f64(regrets.as_ptr().add(i));
            let mask_pos = vcgtq_f64(v, zero); // 1s where v > 0
            let scaled_pos = vmulq_f64(v, pos);
            let scaled_neg = vmulq_f64(v, neg);
            // bsl(mask, a, b) = (mask & a) | (~mask & b) — use scaled_pos
            // where mask is set, scaled_neg otherwise. For `v == 0`, both
            // scaled values are 0 so the choice doesn't matter.
            let blended = vbslq_f64(mask_pos, scaled_pos, scaled_neg);
            vst1q_f64(regrets.as_mut_ptr().add(i), blended);
            i += 2;
        }
        // Trailing scalar tail. Must match scalar semantics exactly
        // (zero is left untouched in scalar; here it's already 0*x=0
        // which is the same value).
        while i < n {
            if regrets[i] > 0.0 {
                regrets[i] *= pos_scale;
            } else if regrets[i] < 0.0 {
                regrets[i] *= neg_scale;
            }
            i += 1;
        }
    }

    /// `strategy_sum[i] *= strat_scale` vectorized.
    ///
    /// # Safety
    /// `strategy` must be a valid mutable slice.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn discount_strategy_sum_neon(strategy: &mut [f64], strat_scale: f64) {
        let n = strategy.len();
        let scale = vdupq_n_f64(strat_scale);
        let mut i = 0usize;
        while i + 2 <= n {
            let v = vld1q_f64(strategy.as_ptr().add(i));
            let scaled = vmulq_f64(v, scale);
            vst1q_f64(strategy.as_mut_ptr().add(i), scaled);
            i += 2;
        }
        while i < n {
            strategy[i] *= strat_scale;
            i += 1;
        }
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn update_strategy_sum_neon(
        strategy_sum: &mut [f64],
        strategy: &[f64],
        own_reach: f64,
    ) {
        let n = strategy_sum.len();
        let own = vdupq_n_f64(own_reach);
        let mut i = 0usize;
        while i + 2 <= n {
            let s = vld1q_f64(strategy_sum.as_ptr().add(i));
            let st = vld1q_f64(strategy.as_ptr().add(i));
            let prod = vmulq_f64(own, st);
            let updated = vaddq_f64(s, prod);
            vst1q_f64(strategy_sum.as_mut_ptr().add(i), updated);
            i += 2;
        }
        while i < n {
            strategy_sum[i] += own_reach * strategy[i];
            i += 1;
        }
    }

    /// DCFR vector-form regret update — `regret[h*A + a] +=
    /// action_value[a*H + h] - node_value[h]`.
    ///
    /// Subtract contiguous action values in pairs, then scatter the updates
    /// into hand-major regret storage.
    ///
    /// Bit-exactness vs scalar: each lane computes `av - node` followed by
    /// `regret += diff` — the same two roundings as the scalar
    /// `update_regret_sum_vector_scalar` reference.
    ///
    /// # Safety
    /// All slices must satisfy: `regret.len() == H*A`,
    /// `action_value.len() == A*H`, `node_value.len() == H`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn update_regret_sum_vector_neon(
        regret: &mut [f64],
        action_value: &[f64],
        node_value: &[f64],
        hand_count: usize,
        action_count: usize,
    ) {
        debug_assert_eq!(regret.len(), hand_count * action_count);
        debug_assert_eq!(action_value.len(), action_count * hand_count);
        debug_assert_eq!(node_value.len(), hand_count);
        for a in 0..action_count {
            let av_base = action_value.as_ptr().add(a * hand_count);
            let mut h = 0usize;
            while h + 2 <= hand_count {
                // Both av and node are contiguous over h.
                let av = vld1q_f64(av_base.add(h));
                let node = vld1q_f64(node_value.as_ptr().add(h));
                let diff = vsubq_f64(av, node);
                // Extract lanes for the scatter-add into hand-major regret.
                let d0 = vgetq_lane_f64::<0>(diff);
                let d1 = vgetq_lane_f64::<1>(diff);
                *regret.get_unchecked_mut(h * action_count + a) += d0;
                *regret.get_unchecked_mut((h + 1) * action_count + a) += d1;
                h += 2;
            }
            while h < hand_count {
                let delta = *av_base.add(h) - *node_value.get_unchecked(h);
                *regret.get_unchecked_mut(h * action_count + a) += delta;
                h += 1;
            }
        }
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn compute_strategy_row_neon(regrets: &[f64], out: &mut [f64]) {
        debug_assert_eq!(regrets.len(), out.len());
        let n = regrets.len();
        let zero = vdupq_n_f64(0.0);
        // Pass 1: clamp regrets into `out` so we can both (a) accumulate
        // the row sum sequentially in scalar order and (b) reuse the
        // clamped values for the divide in pass 2. This matches the scalar
        // shape where `out[a] = if r > 0.0 { r / norm } else { 0.0 }` —
        // the non-positive lanes are already 0.0 after clamp, and
        // `0.0 / norm == 0.0`.
        let mut i = 0usize;
        while i + 2 <= n {
            let v = vld1q_f64(regrets.as_ptr().add(i));
            let clamped = vmaxq_f64(v, zero); // NaN-preserving
            vst1q_f64(out.as_mut_ptr().add(i), clamped);
            i += 2;
        }
        while i < n {
            let r = regrets[i];
            out[i] = if r.is_nan() {
                f64::NAN
            } else if r >= 0.0 {
                r
            } else {
                0.0
            };
            i += 1;
        }
        // Sequential accumulation for bit-parity with scalar `compute_strategy`.
        let mut normalizing = 0.0_f64;
        for v in out.iter() {
            normalizing += *v;
        }
        // Pass 2: divide-by-total or uniform fallback.
        if normalizing > 0.0 {
            let vtot = vdupq_n_f64(normalizing);
            let mut i = 0usize;
            while i + 2 <= n {
                let v = vld1q_f64(out.as_ptr().add(i));
                let scaled = vdivq_f64(v, vtot);
                vst1q_f64(out.as_mut_ptr().add(i), scaled);
                i += 2;
            }
            while i < n {
                out[i] /= normalizing;
                i += 1;
            }
        } else {
            let uniform = 1.0 / (n as f64);
            let vuni = vdupq_n_f64(uniform);
            let mut i = 0usize;
            while i + 2 <= n {
                vst1q_f64(out.as_mut_ptr().add(i), vuni);
                i += 2;
            }
            while i < n {
                out[i] = uniform;
                i += 1;
            }
        }
    }
}
#[cfg(all(target_arch = "x86_64", not(feature = "force_scalar")))]
mod sse2 {
    use core::arch::x86_64::*;

    /// Sign-conditional discount on x86_64 via SSE2. Same semantics as
    /// `discount_regrets_neon`: `r > 0 ⇒ r * pos_scale`, `r < 0 ⇒ r *
    /// neg_scale`, `r == 0 ⇒ 0`.
    ///
    /// Implementation: compute both scaled vectors, then blend via a mask
    /// derived from `_mm_cmpgt_pd(v, 0)` using bitwise AND/ANDNOT/OR (SSE2
    /// has no native `blendv`; that's SSE4.1, which we don't gate on).
    ///
    /// # Safety
    /// `regrets` must be a valid mutable slice. SSE2 loads/stores via
    /// `_mm_loadu_pd` / `_mm_storeu_pd` are unaligned-safe.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub unsafe fn discount_regrets_sse2(regrets: &mut [f64], pos_scale: f64, neg_scale: f64) {
        let n = regrets.len();
        let pos = _mm_set1_pd(pos_scale);
        let neg = _mm_set1_pd(neg_scale);
        let zero = _mm_setzero_pd();
        let mut i = 0usize;
        while i + 2 <= n {
            let v = _mm_loadu_pd(regrets.as_ptr().add(i));
            // mask_pos has all-1 bits in lanes where v > 0, all-0 otherwise.
            let mask_pos = _mm_cmpgt_pd(v, zero);
            let scaled_pos = _mm_mul_pd(v, pos);
            let scaled_neg = _mm_mul_pd(v, neg);
            // Manual SSE2 blend: (mask & scaled_pos) | (~mask & scaled_neg).
            // For v == 0, both scaled values are 0 so the choice is moot.
            let pos_part = _mm_and_pd(mask_pos, scaled_pos);
            let neg_part = _mm_andnot_pd(mask_pos, scaled_neg);
            let blended = _mm_or_pd(pos_part, neg_part);
            _mm_storeu_pd(regrets.as_mut_ptr().add(i), blended);
            i += 2;
        }
        // Trailing scalar tail — matches scalar semantics exactly.
        while i < n {
            if regrets[i] > 0.0 {
                regrets[i] *= pos_scale;
            } else if regrets[i] < 0.0 {
                regrets[i] *= neg_scale;
            }
            i += 1;
        }
    }

    /// `strategy_sum[i] *= strat_scale` vectorized on SSE2 via `_mm_mul_pd`.
    ///
    /// # Safety
    /// `strategy` must be a valid mutable slice.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub unsafe fn discount_strategy_sum_sse2(strategy: &mut [f64], strat_scale: f64) {
        let n = strategy.len();
        let scale = _mm_set1_pd(strat_scale);
        let mut i = 0usize;
        while i + 2 <= n {
            let v = _mm_loadu_pd(strategy.as_ptr().add(i));
            let scaled = _mm_mul_pd(v, scale);
            _mm_storeu_pd(strategy.as_mut_ptr().add(i), scaled);
            i += 2;
        }
        while i < n {
            strategy[i] *= strat_scale;
            i += 1;
        }
    }

    /// DCFR vector-form regret update on x86_64 via SSE2. Semantics:
    /// `regret[h*A + a] += action_value[a*H + h] - node_value[h]`.
    ///
    /// Same shape strategy as the NEON path: outer loop over `a`, inner
    /// over `h` in 2-wide chunks. `_mm_sub_pd` computes the diff over two
    /// contiguous hands; the scatter-add into hand-major `regret` is
    /// scalar (strided write defeats `_mm_storeu_pd`).
    ///
    /// # Safety
    /// All slices must satisfy: `regret.len() == H*A`,
    /// `action_value.len() == A*H`, `node_value.len() == H`. SSE2 is
    /// baseline on every x86_64 target.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub unsafe fn update_regret_sum_vector_sse2(
        regret: &mut [f64],
        action_value: &[f64],
        node_value: &[f64],
        hand_count: usize,
        action_count: usize,
    ) {
        debug_assert_eq!(regret.len(), hand_count * action_count);
        debug_assert_eq!(action_value.len(), action_count * hand_count);
        debug_assert_eq!(node_value.len(), hand_count);
        for a in 0..action_count {
            let av_base = action_value.as_ptr().add(a * hand_count);
            let mut h = 0usize;
            while h + 2 <= hand_count {
                let av = _mm_loadu_pd(av_base.add(h));
                let node = _mm_loadu_pd(node_value.as_ptr().add(h));
                let diff = _mm_sub_pd(av, node);
                // Extract lanes for the scatter-add into hand-major regret.
                // _mm_cvtsd_f64 reads lane 0; lane 1 needs an unpackhi or
                // store-and-read. Store to a 2-element buffer is the
                // cleanest cross-version approach.
                let mut buf = [0.0f64; 2];
                _mm_storeu_pd(buf.as_mut_ptr(), diff);
                *regret.get_unchecked_mut(h * action_count + a) += buf[0];
                *regret.get_unchecked_mut((h + 1) * action_count + a) += buf[1];
                h += 2;
            }
            while h < hand_count {
                let delta = *av_base.add(h) - *node_value.get_unchecked(h);
                *regret.get_unchecked_mut(h * action_count + a) += delta;
                h += 1;
            }
        }
    }

    /// `strategy_sum[i] += own_reach * strategy[i]` — vectorized via SSE2,
    /// bit-identical to scalar (two roundings: `_mm_mul_pd` then
    /// `_mm_add_pd`, not a fused multiply-add). See
    /// [`super::neon::update_strategy_sum_neon`] for the rationale on why
    /// we avoid FMA on this kernel.
    ///
    /// # Safety
    /// `strategy_sum` and `strategy` must have identical length; SSE2
    /// loads/stores via `_mm_loadu_pd` / `_mm_storeu_pd` are
    /// unaligned-safe.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub unsafe fn update_strategy_sum_sse2(
        strategy_sum: &mut [f64],
        strategy: &[f64],
        own_reach: f64,
    ) {
        debug_assert_eq!(strategy_sum.len(), strategy.len());
        let n = strategy_sum.len();
        let own = _mm_set1_pd(own_reach);
        let mut i = 0usize;
        while i + 2 <= n {
            let s = _mm_loadu_pd(strategy_sum.as_ptr().add(i));
            let st = _mm_loadu_pd(strategy.as_ptr().add(i));
            let prod = _mm_mul_pd(own, st);
            let updated = _mm_add_pd(s, prod);
            _mm_storeu_pd(strategy_sum.as_mut_ptr().add(i), updated);
            i += 2;
        }
        while i < n {
            strategy_sum[i] += own_reach * strategy[i];
            i += 1;
        }
    }

    /// Fused regret-matching for one hand row via SSE2.
    ///
    /// Same semantics as `compute_strategy_row_scalar`: clamp regrets to
    /// positives via `_mm_max_pd` (NaN-preserving on x86 by spec — matches
    /// NEON `vmaxq_f64`), sum sequentially for bit-parity with scalar, then
    /// divide each lane (positives) by the total, or fall back to uniform
    /// `1/A` when the total is zero.
    ///
    /// 2-lane main loop via `__m128d`; scalar tail for `n % 2 == 1`.
    ///
    /// # Safety
    /// `regrets` and `out` must have equal length. SSE2 loads/stores via
    /// `_mm_loadu_pd` / `_mm_storeu_pd` are unaligned-safe.
    #[target_feature(enable = "sse2")]
    #[inline]
    pub unsafe fn compute_strategy_row_sse2(regrets: &[f64], out: &mut [f64]) {
        debug_assert_eq!(regrets.len(), out.len());
        let n = regrets.len();
        let zero = _mm_setzero_pd();
        // Pass 1: clamp regrets into `out`. Non-positives become 0.0 so
        // the divide in pass 2 gives 0.0 / norm == 0.0 (matching scalar).
        let mut i = 0usize;
        while i + 2 <= n {
            let v = _mm_loadu_pd(regrets.as_ptr().add(i));
            let clamped = _mm_max_pd(v, zero); // NaN-preserving on x86 by spec
            _mm_storeu_pd(out.as_mut_ptr().add(i), clamped);
            i += 2;
        }
        while i < n {
            let r = regrets[i];
            out[i] = if r.is_nan() {
                f64::NAN
            } else if r >= 0.0 {
                r
            } else {
                0.0
            };
            i += 1;
        }
        // Sequential accumulation for bit-parity with scalar.
        let mut normalizing = 0.0_f64;
        for v in out.iter() {
            normalizing += *v;
        }
        // Pass 2: divide-by-total or uniform fallback.
        if normalizing > 0.0 {
            let vtot = _mm_set1_pd(normalizing);
            let mut i = 0usize;
            while i + 2 <= n {
                let v = _mm_loadu_pd(out.as_ptr().add(i));
                let scaled = _mm_div_pd(v, vtot);
                _mm_storeu_pd(out.as_mut_ptr().add(i), scaled);
                i += 2;
            }
            while i < n {
                out[i] /= normalizing;
                i += 1;
            }
        } else {
            let uniform = 1.0 / (n as f64);
            let vuni = _mm_set1_pd(uniform);
            let mut i = 0usize;
            while i + 2 <= n {
                _mm_storeu_pd(out.as_mut_ptr().add(i), vuni);
                i += 2;
            }
            while i < n {
                out[i] = uniform;
                i += 1;
            }
        }
    }
}
#[cfg(all(target_arch = "x86_64", not(feature = "force_scalar")))]
mod avx2 {
    use core::arch::x86_64::*;

    /// Sign-conditional discount via AVX2. Same semantics as
    /// `discount_regrets_sse2`/`discount_regrets_scalar`. Processes 4 f64
    /// lanes per iteration via `__m256d`, then drops to 2-lane SSE2 then
    /// scalar for the tail (3/2/1 trailing lanes respectively).
    ///
    /// # Safety
    /// `regrets` must be a valid mutable slice. AVX2 loads/stores via
    /// `_mm256_loadu_pd` / `_mm256_storeu_pd` are unaligned-safe. Caller
    /// MUST have verified `is_x86_feature_detected!("avx2")` (the
    /// `#[target_feature(enable = "avx2")]` attribute makes the compiler
    /// emit AVX2 instructions; calling on a non-AVX2 host is UB).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn discount_regrets_avx2(regrets: &mut [f64], pos_scale: f64, neg_scale: f64) {
        let n = regrets.len();
        let pos = _mm256_set1_pd(pos_scale);
        let neg = _mm256_set1_pd(neg_scale);
        let zero = _mm256_setzero_pd();
        let mut i = 0usize;
        // 4-lane AVX2 main loop.
        while i + 4 <= n {
            let v = _mm256_loadu_pd(regrets.as_ptr().add(i));
            // mask_pos: all-1 bits in lanes where v > 0, all-0 otherwise.
            // _CMP_GT_OQ = ordered, non-signaling, "greater than" (matches
            // SSE2 `_mm_cmpgt_pd` which is also ordered greater-than).
            let mask_pos = _mm256_cmp_pd::<_CMP_GT_OQ>(v, zero);
            let scaled_pos = _mm256_mul_pd(v, pos);
            let scaled_neg = _mm256_mul_pd(v, neg);
            // Manual AVX blend: (mask & scaled_pos) | (~mask & scaled_neg).
            // For v == 0, both scaled values are 0 so the choice is moot.
            let pos_part = _mm256_and_pd(mask_pos, scaled_pos);
            let neg_part = _mm256_andnot_pd(mask_pos, scaled_neg);
            let blended = _mm256_or_pd(pos_part, neg_part);
            _mm256_storeu_pd(regrets.as_mut_ptr().add(i), blended);
            i += 4;
        }
        // 2-lane SSE2 epilogue (n % 4 == 2 or 3).
        let pos2 = _mm_set1_pd(pos_scale);
        let neg2 = _mm_set1_pd(neg_scale);
        let zero2 = _mm_setzero_pd();
        while i + 2 <= n {
            let v = _mm_loadu_pd(regrets.as_ptr().add(i));
            let mask_pos = _mm_cmpgt_pd(v, zero2);
            let scaled_pos = _mm_mul_pd(v, pos2);
            let scaled_neg = _mm_mul_pd(v, neg2);
            let pos_part = _mm_and_pd(mask_pos, scaled_pos);
            let neg_part = _mm_andnot_pd(mask_pos, scaled_neg);
            let blended = _mm_or_pd(pos_part, neg_part);
            _mm_storeu_pd(regrets.as_mut_ptr().add(i), blended);
            i += 2;
        }
        // Final scalar tail (single lane).
        while i < n {
            if regrets[i] > 0.0 {
                regrets[i] *= pos_scale;
            } else if regrets[i] < 0.0 {
                regrets[i] *= neg_scale;
            }
            i += 1;
        }
    }

    /// `strategy_sum[i] *= strat_scale` vectorized via AVX2 (4 f64 lanes).
    ///
    /// # Safety
    /// `strategy` must be a valid mutable slice; caller MUST have verified
    /// `is_x86_feature_detected!("avx2")`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn discount_strategy_sum_avx2(strategy: &mut [f64], strat_scale: f64) {
        let n = strategy.len();
        let scale = _mm256_set1_pd(strat_scale);
        let mut i = 0usize;
        while i + 4 <= n {
            let v = _mm256_loadu_pd(strategy.as_ptr().add(i));
            let scaled = _mm256_mul_pd(v, scale);
            _mm256_storeu_pd(strategy.as_mut_ptr().add(i), scaled);
            i += 4;
        }
        // 2-lane SSE2 epilogue.
        let scale2 = _mm_set1_pd(strat_scale);
        while i + 2 <= n {
            let v = _mm_loadu_pd(strategy.as_ptr().add(i));
            let scaled = _mm_mul_pd(v, scale2);
            _mm_storeu_pd(strategy.as_mut_ptr().add(i), scaled);
            i += 2;
        }
        while i < n {
            strategy[i] *= strat_scale;
            i += 1;
        }
    }

    /// `strategy_sum[i] += own_reach * strategy[i]` — vectorized via AVX2
    /// (4-lane f64). Bit-identical to scalar on each lane (two roundings:
    /// `_mm256_mul_pd` then `_mm256_add_pd`, not FMA — see
    /// [`super::neon::update_strategy_sum_neon`] for rationale).
    ///
    /// Tail handling: 2-lane SSE2 epilogue for `n % 4 ∈ {2, 3}`, then
    /// 1-lane scalar.
    ///
    /// # Safety
    /// `strategy_sum` and `strategy` must have identical length. AVX2
    /// loads/stores via `_mm256_loadu_pd` / `_mm256_storeu_pd` are
    /// unaligned-safe. Caller MUST have verified
    /// `std::is_x86_feature_detected!("avx2")` (the
    /// `#[target_feature(enable = "avx2")]` attribute makes the compiler
    /// emit AVX2 instructions; calling on a non-AVX2 host is UB).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn update_strategy_sum_avx2(
        strategy_sum: &mut [f64],
        strategy: &[f64],
        own_reach: f64,
    ) {
        debug_assert_eq!(strategy_sum.len(), strategy.len());
        let n = strategy_sum.len();
        let own = _mm256_set1_pd(own_reach);
        let mut i = 0usize;
        // 4-lane AVX2 main loop.
        while i + 4 <= n {
            let s = _mm256_loadu_pd(strategy_sum.as_ptr().add(i));
            let st = _mm256_loadu_pd(strategy.as_ptr().add(i));
            let prod = _mm256_mul_pd(own, st);
            let updated = _mm256_add_pd(s, prod);
            _mm256_storeu_pd(strategy_sum.as_mut_ptr().add(i), updated);
            i += 4;
        }
        // 2-lane SSE2 epilogue (n % 4 ∈ {2, 3}).
        let own2 = _mm_set1_pd(own_reach);
        while i + 2 <= n {
            let s = _mm_loadu_pd(strategy_sum.as_ptr().add(i));
            let st = _mm_loadu_pd(strategy.as_ptr().add(i));
            let prod = _mm_mul_pd(own2, st);
            let updated = _mm_add_pd(s, prod);
            _mm_storeu_pd(strategy_sum.as_mut_ptr().add(i), updated);
            i += 2;
        }
        // 1-lane scalar tail.
        while i < n {
            strategy_sum[i] += own_reach * strategy[i];
            i += 1;
        }
    }

    /// Fused regret-matching for one hand row via AVX2.
    ///
    /// Same semantics as `compute_strategy_row_scalar` / `_sse2`. 4-lane
    /// main loop via `_mm256_max_pd` + `_mm256_div_pd`; 2-lane SSE2
    /// epilogue + scalar tail for `n % 4`. Sequential sum for bit-parity.
    ///
    /// # Safety
    /// `regrets` and `out` must have equal length. Caller MUST have verified
    /// `is_x86_feature_detected!("avx2")` (the `#[target_feature(enable =
    /// "avx2")]` attribute makes the compiler emit AVX2 instructions; calling
    /// on a non-AVX2 host is UB).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn compute_strategy_row_avx2(regrets: &[f64], out: &mut [f64]) {
        debug_assert_eq!(regrets.len(), out.len());
        let n = regrets.len();
        let zero256 = _mm256_setzero_pd();
        // Pass 1a: 4-lane AVX2 clamp.
        let mut i = 0usize;
        while i + 4 <= n {
            let v = _mm256_loadu_pd(regrets.as_ptr().add(i));
            let clamped = _mm256_max_pd(v, zero256); // NaN-preserving on x86
            _mm256_storeu_pd(out.as_mut_ptr().add(i), clamped);
            i += 4;
        }
        // Pass 1b: 2-lane SSE2 clamp epilogue.
        let zero128 = _mm_setzero_pd();
        while i + 2 <= n {
            let v = _mm_loadu_pd(regrets.as_ptr().add(i));
            let clamped = _mm_max_pd(v, zero128);
            _mm_storeu_pd(out.as_mut_ptr().add(i), clamped);
            i += 2;
        }
        while i < n {
            let r = regrets[i];
            out[i] = if r.is_nan() {
                f64::NAN
            } else if r >= 0.0 {
                r
            } else {
                0.0
            };
            i += 1;
        }
        // Sequential accumulation for bit-parity with scalar.
        let mut normalizing = 0.0_f64;
        for v in out.iter() {
            normalizing += *v;
        }
        // Pass 2: divide-by-total or uniform fallback.
        if normalizing > 0.0 {
            let vtot256 = _mm256_set1_pd(normalizing);
            let mut i = 0usize;
            while i + 4 <= n {
                let v = _mm256_loadu_pd(out.as_ptr().add(i));
                let scaled = _mm256_div_pd(v, vtot256);
                _mm256_storeu_pd(out.as_mut_ptr().add(i), scaled);
                i += 4;
            }
            let vtot128 = _mm_set1_pd(normalizing);
            while i + 2 <= n {
                let v = _mm_loadu_pd(out.as_ptr().add(i));
                let scaled = _mm_div_pd(v, vtot128);
                _mm_storeu_pd(out.as_mut_ptr().add(i), scaled);
                i += 2;
            }
            while i < n {
                out[i] /= normalizing;
                i += 1;
            }
        } else {
            let uniform = 1.0 / (n as f64);
            let vuni256 = _mm256_set1_pd(uniform);
            let mut i = 0usize;
            while i + 4 <= n {
                _mm256_storeu_pd(out.as_mut_ptr().add(i), vuni256);
                i += 4;
            }
            let vuni128 = _mm_set1_pd(uniform);
            while i + 2 <= n {
                _mm_storeu_pd(out.as_mut_ptr().add(i), vuni128);
                i += 2;
            }
            while i < n {
                out[i] = uniform;
                i += 1;
            }
        }
    }
}
#[inline]
pub fn discount_regrets(regrets: &mut [f64], pos_scale: f64, neg_scale: f64) {
    #[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
    // SAFETY: NEON is unconditionally available on AArch64 (Apple Silicon +
    // all aarch64 macOS targets); the function reads/writes within the
    // slice bounds and uses unaligned loads/stores.
    unsafe {
        neon::discount_regrets_neon(regrets, pos_scale, neg_scale)
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_arch = "aarch64"),
        not(feature = "force_scalar")
    ))]
    {
        // Runtime dispatch: prefer AVX2 (4-lane f64) if the host advertises
        // it, otherwise drop to SSE2 (baseline on x86_64). Scalar is the
        // final fallback if AVX2/SSE2 are both somehow unavailable (which
        // shouldn't happen — SSE2 is x86_64-ABI baseline — but the branch
        // is here for completeness).
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at run time; slice bounds checked;
            // loads/stores are unaligned-safe.
            unsafe { avx2::discount_regrets_avx2(regrets, pos_scale, neg_scale) }
        } else if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 detected (baseline on x86_64); slice bounds
            // checked; loads/stores are unaligned-safe.
            unsafe { sse2::discount_regrets_sse2(regrets, pos_scale, neg_scale) }
        } else {
            discount_regrets_scalar(regrets, pos_scale, neg_scale)
        }
    }
    #[cfg(any(
        feature = "force_scalar",
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    discount_regrets_scalar(regrets, pos_scale, neg_scale)
}

/// Strategy-sum discount — public dispatch.
///
/// Dispatch order matches [`discount_regrets`]: NEON (aarch64, compile-time)
/// \> AVX2 (x86_64, runtime-detected via `is_x86_feature_detected!`) \> SSE2
/// (x86_64 baseline) \> scalar.
#[inline]
pub fn discount_strategy_sum(strategy: &mut [f64], strat_scale: f64) {
    #[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
    // SAFETY: see discount_regrets.
    unsafe {
        neon::discount_strategy_sum_neon(strategy, strat_scale)
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_arch = "aarch64"),
        not(feature = "force_scalar")
    ))]
    {
        // Runtime dispatch: prefer AVX2 (4-lane f64) if the host advertises
        // it, else drop to SSE2 (baseline on x86_64), else scalar.
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at run time; slice valid; unaligned loads/stores.
            unsafe { avx2::discount_strategy_sum_avx2(strategy, strat_scale) }
        } else if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 baseline on x86_64; slice valid; unaligned loads/stores.
            unsafe { sse2::discount_strategy_sum_sse2(strategy, strat_scale) }
        } else {
            discount_strategy_sum_scalar(strategy, strat_scale)
        }
    }
    #[cfg(any(
        feature = "force_scalar",
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    discount_strategy_sum_scalar(strategy, strat_scale)
}
#[inline]
pub fn update_regret_sum_vector(
    regret: &mut [f64],
    action_value: &[f64],
    node_value: &[f64],
    hand_count: usize,
    action_count: usize,
) {
    let size = hand_count.checked_mul(action_count).expect("regret shape");
    assert_eq!(regret.len(), size);
    assert_eq!(action_value.len(), size);
    assert_eq!(node_value.len(), hand_count);
    #[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
    // SAFETY: NEON is baseline on aarch64; shape pre-conditions are
    // debug-asserted in the kernel and statically enforced by the call site.
    unsafe {
        neon::update_regret_sum_vector_neon(
            regret,
            action_value,
            node_value,
            hand_count,
            action_count,
        )
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_arch = "aarch64"),
        not(feature = "force_scalar")
    ))]
    // SAFETY: SSE2 is baseline on every x86_64 target; shape pre-conditions
    // are debug-asserted in the kernel.
    unsafe {
        sse2::update_regret_sum_vector_sse2(
            regret,
            action_value,
            node_value,
            hand_count,
            action_count,
        )
    }
    #[cfg(any(
        feature = "force_scalar",
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    update_regret_sum_vector_scalar(regret, action_value, node_value, hand_count, action_count)
}

/// Strategy-sum update — public dispatch.
///
/// Dispatch order:
///   - `aarch64` (compile-time) + not `force_scalar` → NEON (`vmulq_f64` +
///     `vaddq_f64`, 2-lane f64, two roundings — bit-identical to scalar)
///   - `x86_64` (compile-time) + not `force_scalar`, AVX2 detected at run
///     time via `std::is_x86_feature_detected!("avx2")` → AVX2
///     (`_mm256_mul_pd` + `_mm256_add_pd`, 4-lane f64, two roundings)
///   - `x86_64` (compile-time) + not `force_scalar`, no AVX2 → SSE2
///     (`_mm_mul_pd` + `_mm_add_pd`, 2-lane f64 baseline on x86_64)
///   - else (incl. `force_scalar`) → scalar fallback
#[inline]
pub fn update_strategy_sum(strategy_sum: &mut [f64], strategy: &[f64], own_reach: f64) {
    assert_eq!(strategy_sum.len(), strategy.len());
    #[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
    // SAFETY: NEON; matched-length slices bounds-checked.
    unsafe {
        neon::update_strategy_sum_neon(strategy_sum, strategy, own_reach)
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_arch = "aarch64"),
        not(feature = "force_scalar")
    ))]
    {
        // Runtime dispatch: prefer AVX2 (4-lane f64) if the host advertises
        // it, else drop to SSE2 (baseline on x86_64), else scalar (defensive
        // — SSE2 is x86_64-ABI baseline so this branch should never run).
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at run time; slice bounds checked;
            // loads/stores are unaligned-safe.
            unsafe { avx2::update_strategy_sum_avx2(strategy_sum, strategy, own_reach) }
        } else if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 baseline on x86_64; slice bounds checked; loads/stores unaligned-safe.
            unsafe { sse2::update_strategy_sum_sse2(strategy_sum, strategy, own_reach) }
        } else {
            update_strategy_sum_scalar(strategy_sum, strategy, own_reach)
        }
    }
    #[cfg(any(
        feature = "force_scalar",
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    update_strategy_sum_scalar(strategy_sum, strategy, own_reach)
}

/// Fused regret-matching for one hand row —
/// public dispatch.
///
/// Equivalent to the per-hand body of `VectorDCFR::compute_strategy`:
/// clamp regrets to positives, sum sequentially, divide each positive
/// by the total, or fill with uniform `1/A` when total is zero.
///
/// Dispatch order:
///   - `aarch64` + not `force_scalar` → NEON (compile-time, always present)
///   - `x86_64` + not `force_scalar` → AVX2 if `is_x86_feature_detected!`
///     at runtime, else SSE2 (baseline on x86_64), else scalar.
///   - else → scalar fallback
#[inline]
pub fn compute_strategy_row(regrets: &[f64], out: &mut [f64]) {
    assert_eq!(regrets.len(), out.len());
    #[cfg(all(target_arch = "aarch64", not(feature = "force_scalar")))]
    // SAFETY: NEON is unconditionally available on AArch64; equal-length
    // slices bounds-checked; loads/stores are unaligned-safe.
    unsafe {
        neon::compute_strategy_row_neon(regrets, out)
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_arch = "aarch64"),
        not(feature = "force_scalar")
    ))]
    {
        // SAFETY: AVX2 (when detected) / SSE2 (always baseline on x86_64).
        // Slice bounds checked; loads/stores unaligned-safe.
        if std::is_x86_feature_detected!("avx2") {
            unsafe { avx2::compute_strategy_row_avx2(regrets, out) }
        } else {
            unsafe { sse2::compute_strategy_row_sse2(regrets, out) }
        }
    }
    #[cfg(any(
        feature = "force_scalar",
        not(any(target_arch = "aarch64", target_arch = "x86_64"))
    ))]
    compute_strategy_row_scalar(regrets, out)
}
