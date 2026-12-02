//! Scores one exponent pair of the `f64` search four values at a time with AVX2.

use super::vector::{Range, Scale, Seen};
use super::{ALPFloat, Exponents, patch_bytes};
use std::arch::x86_64::*;

/// `2^63`, the first magnitude `i64` cannot hold.
const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;

/// Scores the pair like [`super::estimate_scaled`] does for `f64`, with the whole per-pair loop in
/// one function that has AVX2 enabled, so that the methods of [`Lanes`] inline into it.
///
/// Returns the pair's exact size, or `None` once a lower bound exceeds `limit`, or reaches it
/// when `tie_loses`.
///
/// The bound is checked after each chunk of eight values, not after the first four as the scalar
/// path does, and the values past the last chunk stop the pair only through the exceptions. So a
/// pair can be stopped here and not by the scalar path, for example eight `NaN`s and then `1.0`
/// at limit 80 with `tie_loses`, or the other way round. What both decide the same way is whether
/// the pair can beat `limit`: a pair stopped here cannot, and a pair that comes back with its
/// exact size exceeds `limit` (or equals it when `tie_loses`) if it cannot, so the caller
/// discards it just the same.
///
/// The slices stay memory-safe if their lengths differ, since scoring stops at the shorter, but
/// then the size means nothing.
///
/// Only `private::Sealed::pair_scorer` and [`search`] call this, and only after the CPU is known
/// to support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn score_pair(
    values: &[f64],
    scaled: &[f64],
    exponents: Exponents,
    limit: usize,
    tie_loses: bool,
) -> Option<usize> {
    let len = values.len();
    let scale = Scale::of(exponents);
    // SAFETY: AVX2 is enabled for this function.
    let mut lanes = unsafe { Lanes::new() };

    let (chunks, remainder) = values.as_chunks::<8>();
    let (scaled_chunks, scaled_remainder) = scaled.as_chunks::<8>();
    for (chunk, scaled_chunk) in chunks.iter().zip(scaled_chunks) {
        // SAFETY: as above.
        unsafe { lanes.score(chunk, scaled_chunk, scale) };
        if limit != usize::MAX {
            // SAFETY: as above.
            let bound = unsafe { lanes.seen() }.lower_bound(len);
            if bound > limit || (tie_loses && bound == limit) {
                return None;
            }
        }
    }
    // SAFETY: as above.
    let mut seen = unsafe { lanes.seen() };
    score_tail(&mut seen, remainder, scaled_remainder, scale, limit)?;
    Some(seen.size(len))
}

/// [`super::search_sample`] over [`score_pair`], with AVX2 enabled for the whole search, so that
/// the scorer can be inlined into it instead of being called for every pair.
///
/// A build that enables AVX2 everywhere inlines the scorer into the search as it is, so it does
/// not have this function.
///
/// Only `private::Sealed::search_vectorized` calls this, and only after it has found that the CPU
/// supports AVX2.
#[cfg(not(target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub(super) fn search(sample: &[f64], hint: Option<Exponents>) -> Exponents {
    // The closure takes on this function's instructions, so it may call the scorer.
    let score = |values: &[f64], scaled: &[f64], exponents, limit, tie_loses| {
        score_pair(values, scaled, exponents, limit, tie_loses)
    };
    super::search_sample(sample, hint, score)
}

fn widen(range: &mut Range, value: f64) {
    *range = Some(range.map_or((value, value), |(min, max)| {
        (min.min(value), max.max(value))
    }));
}

/// Scores the values after the last whole chunk of eight, one at a time, the way the scalar path
/// does, including the stop once the exceptions alone cost more than `limit`.
#[inline(always)]
fn score_tail(
    seen: &mut Seen,
    values: &[f64],
    scaled: &[f64],
    scale: Scale,
    limit: usize,
) -> Option<()> {
    for (&value, &scaled) in values.iter().zip(scaled) {
        let rounded = (scaled * scale.inverse_f).fast_round();
        let encoded = rounded.as_int() as f64;
        let decoded = encoded * scale.power_f * scale.inverse_e;
        widen(&mut seen.all, encoded);
        if decoded.is_eq(value) {
            widen(&mut seen.kept, encoded);
        } else {
            seen.patches += 1;
            if seen.patches * patch_bytes::<f64>() > limit {
                return None;
            }
        }
    }
    Some(())
}

/// Running bounds in four lanes.
///
/// AVX2 has no packed conversion between `f64` and `i64`, so the encoded values stay `f64` and
/// the conversion `rounded as i64 as f64` is reproduced exactly:
///
/// - Clamping to `+-2^63` matches the saturation of `as i64`. `i64::MAX` comes back as `2^63`,
///   which orders the same, so bounds held in `f64` give the bit width the `i64` bounds give.
/// - Truncating toward zero is needed even though the value was rounded to an integer, because
///   rounding by the sweet number leaves a fraction on negative values between `-2^52` and
///   `-2^51`, where the floats are spaced by `0.5`, and `as i64` truncates it.
/// - No `-0.0` reaches the bounds, though the integer zero converts back to positive zero:
///   `(x + SWEET) - SWEET` is never `-0.0`, nor a value in `(-1, 0)` that truncation would turn
///   into `-0.0`.
/// - `NaN` becomes `0.0`, as `NaN as i64` is zero. Without this the clamp, whose result for a
///   `NaN` operand is its second operand, would give `-2^63`.
///
/// The kept bounds start at `+-infinity`, which no encoded value reaches. An exception passes
/// `NaN` instead of its value, and `VMINPD` and `VMAXPD` return their second operand when either
/// is `NaN`, so with the running bound as the second operand the exception drops out.
struct Lanes {
    kept_min: __m256d,
    kept_max: __m256d,
    all_min: __m256d,
    all_max: __m256d,
    patches: __m256i,
}

/// Every method is unsafe because it runs AVX2 instructions. The caller must have AVX2 enabled, so
/// that the methods inline into it.
impl Lanes {
    /// Bounds that have seen nothing.
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: the caller has AVX2 enabled.
        unsafe {
            Self {
                kept_min: _mm256_set1_pd(f64::INFINITY),
                kept_max: _mm256_set1_pd(f64::NEG_INFINITY),
                all_min: _mm256_set1_pd(f64::INFINITY),
                all_max: _mm256_set1_pd(f64::NEG_INFINITY),
                patches: _mm256_setzero_si256(),
            }
        }
    }

    /// Scores the next eight values.
    #[inline(always)]
    unsafe fn score(&mut self, values: &[f64; 8], scaled: &[f64; 8], scale: Scale) {
        // SAFETY: the caller has AVX2 enabled, and each array holds the two registers loaded.
        unsafe {
            let sweet = _mm256_set1_pd(f64::SWEET);
            let inverse_f = _mm256_set1_pd(scale.inverse_f);
            let power_f = _mm256_set1_pd(scale.power_f);
            let inverse_e = _mm256_set1_pd(scale.inverse_e);
            let low = _mm256_set1_pd(-TWO_POW_63);
            let high = _mm256_set1_pd(TWO_POW_63);
            let ones = _mm256_set1_epi64x(-1);
            for half in 0..2 {
                let value = _mm256_loadu_pd(values.as_ptr().add(half * 4));
                let scaled = _mm256_loadu_pd(scaled.as_ptr().add(half * 4));
                let rounded = _mm256_sub_pd(
                    _mm256_add_pd(_mm256_mul_pd(scaled, inverse_f), sweet),
                    sweet,
                );
                let ordered = _mm256_cmp_pd::<_CMP_ORD_Q>(rounded, rounded);
                let clamped = _mm256_min_pd(_mm256_max_pd(rounded, low), high);
                let truncated =
                    _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(clamped);
                let encoded = _mm256_and_pd(truncated, ordered);
                let decoded = _mm256_mul_pd(_mm256_mul_pd(encoded, power_f), inverse_e);
                let kept =
                    _mm256_cmpeq_epi64(_mm256_castpd_si256(decoded), _mm256_castpd_si256(value));
                let missed = _mm256_xor_si256(kept, ones);
                let kept_encoded =
                    _mm256_castsi256_pd(_mm256_or_si256(_mm256_castpd_si256(encoded), missed));
                self.kept_min = _mm256_min_pd(kept_encoded, self.kept_min);
                self.kept_max = _mm256_max_pd(kept_encoded, self.kept_max);
                self.all_min = _mm256_min_pd(encoded, self.all_min);
                self.all_max = _mm256_max_pd(encoded, self.all_max);
                // A missed lane is all ones, which is minus one.
                self.patches = _mm256_sub_epi64(self.patches, missed);
            }
        }
    }

    /// The bounds so far, with the lanes folded together.
    #[inline(always)]
    unsafe fn seen(&self) -> Seen {
        // SAFETY: the caller has AVX2 enabled.
        unsafe {
            let fold = |min: __m256d, max: __m256d| {
                let min = _mm_min_pd(_mm256_castpd256_pd128(min), _mm256_extractf128_pd::<1>(min));
                let max = _mm_max_pd(_mm256_castpd256_pd128(max), _mm256_extractf128_pd::<1>(max));
                let min = _mm_cvtsd_f64(_mm_min_sd(min, _mm_unpackhi_pd(min, min)));
                let max = _mm_cvtsd_f64(_mm_max_sd(max, _mm_unpackhi_pd(max, max)));
                // A bound that saw nothing is still at its infinity, and then min exceeds max.
                (min <= max).then_some((min, max))
            };
            let pairs = _mm_add_epi64(
                _mm256_castsi256_si128(self.patches),
                _mm256_extracti128_si256::<1>(self.patches),
            );
            let patches = _mm_cvtsi128_si64(_mm_add_epi64(pairs, _mm_unpackhi_epi64(pairs, pairs)));
            Seen {
                kept: fold(self.kept_min, self.kept_max),
                all: fold(self.all_min, self.all_max),
                patches: patches as usize,
            }
        }
    }
}
