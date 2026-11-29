//! Scores one exponent pair of the `f64` search two values at a time with NEON.

use super::vector::{Range, Scale, Seen};
use super::{ALPFloat, Exponents, patch_bytes};
use std::arch::aarch64::*;

/// Scores the pair like [`super::estimate_scaled`] does for `f64`.
///
/// NEON is part of every `aarch64` target this module is compiled for, so no detection is needed.
///
/// Returns the pair's exact size, or `None` once a lower bound exceeds `limit`, or reaches it
/// when `tie_loses`.
///
/// The bound is checked after each chunk of eight values, not after the first four as the scalar
/// path does, and of the values past the last chunk only a last odd one can stop the pair,
/// through its exception. So a pair can be stopped here and not by the scalar path, for example
/// eight `NaN`s and then `1.0` at limit 80 with `tie_loses`, or the other way round. What both
/// decide the same way is whether the pair can beat `limit`: a pair stopped here cannot, and a
/// pair that comes back with its exact size exceeds `limit` (or equals it when `tie_loses`) if it
/// cannot, so the caller discards it just the same.
///
/// The slices stay memory-safe if their lengths differ, since scoring stops at the shorter, but
/// then the size means nothing.
pub(super) fn score_pair(
    values: &[f64],
    scaled: &[f64],
    exponents: Exponents,
    limit: usize,
    tie_loses: bool,
) -> Option<usize> {
    let len = values.len();
    let scale = Scale::of(exponents);
    // SAFETY: this module is compiled only when NEON is enabled for the target.
    let mut lanes = unsafe { Lanes::new() };

    let (chunks, remainder) = values.as_chunks::<8>();
    let (scaled_chunks, scaled_remainder) = scaled.as_chunks::<8>();
    for (chunk, scaled_chunk) in chunks.iter().zip(scaled_chunks) {
        // SAFETY: as above.
        unsafe { lanes.score(chunk, scaled_chunk, scale) };
        if limit != usize::MAX {
            // SAFETY: as above.
            let bound = unsafe { lanes.seen() }.lower_bound(len);
            // Past the limit, or at it when a tie loses, as one comparison and so one branch.
            if bound + usize::from(tie_loses) > limit {
                return None;
            }
        }
    }
    let (pairs, odd) = remainder.as_chunks::<2>();
    let (scaled_pairs, scaled_odd) = scaled_remainder.as_chunks::<2>();
    // SAFETY: as above.
    unsafe { lanes.score_pairs(pairs, scaled_pairs, scale) };
    // SAFETY: as above.
    let mut seen = unsafe { lanes.seen() };
    score_tail(&mut seen, odd, scaled_odd, scale, limit)?;
    Some(seen.size(len))
}

fn widen(range: &mut Range, value: f64) {
    *range = Some(range.map_or((value, value), |(min, max)| {
        (min.min(value), max.max(value))
    }));
}

/// Scores values one at a time, the way the scalar path does, including the stop once the
/// exceptions alone cost more than `limit`. Only a last odd value comes here.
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

/// Running bounds in two lanes.
///
/// NEON converts between `f64` and `i64` directly, and `FCVTZS` truncates toward zero, saturates
/// and maps `NaN` to zero as `as i64` does, so `rounded as i64 as f64` is one instruction each
/// way. `i64::MAX` comes back as `2^63`, which orders the same, as [`super::vector`] explains.
///
/// Every bound starts as `NaN`, and `FMINNM` and `FMAXNM` return the other operand when one is
/// `NaN`. An exception passes `NaN` in place of its value, so it drops out of the kept bounds, and
/// a bound that saw nothing is still `NaN` once the lanes are folded.
struct Lanes {
    kept_min: float64x2_t,
    kept_max: float64x2_t,
    all_min: float64x2_t,
    all_max: float64x2_t,
    patches: uint64x2_t,
}

/// Every method is unsafe because it runs NEON instructions, which the target of this module
/// always has.
impl Lanes {
    /// Bounds that have seen nothing.
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: NEON is enabled for the target.
        unsafe {
            let nan = vdupq_n_f64(f64::NAN);
            Self {
                kept_min: nan,
                kept_max: nan,
                all_min: nan,
                all_max: nan,
                patches: vdupq_n_u64(0),
            }
        }
    }

    /// Scores the two values of one register, `value` and the same values multiplied by `10^e`,
    /// except for the count of exceptions. Returns the lanes that did not round-trip, as all
    /// ones, for the caller to count.
    #[inline(always)]
    unsafe fn score_register(
        &mut self,
        value: float64x2_t,
        scaled: float64x2_t,
        scale: Scale,
    ) -> uint64x2_t {
        // SAFETY: NEON is enabled for the target.
        unsafe {
            let sweet = vdupq_n_f64(f64::SWEET);
            let inverse_f = vdupq_n_f64(scale.inverse_f);
            let power_f = vdupq_n_f64(scale.power_f);
            let inverse_e = vdupq_n_f64(scale.inverse_e);
            let ones = vdupq_n_u64(u64::MAX);
            let rounded = vsubq_f64(vaddq_f64(vmulq_f64(scaled, inverse_f), sweet), sweet);
            let encoded = vcvtq_f64_s64(vcvtq_s64_f64(rounded));
            let decoded = vmulq_f64(vmulq_f64(encoded, power_f), inverse_e);
            let kept = vceqq_u64(vreinterpretq_u64_f64(decoded), vreinterpretq_u64_f64(value));
            // All ones is a `NaN`, so a missed lane leaves the kept bounds alone.
            let kept_encoded =
                vreinterpretq_f64_u64(vornq_u64(vreinterpretq_u64_f64(encoded), kept));
            self.kept_min = vminnmq_f64(self.kept_min, kept_encoded);
            self.kept_max = vmaxnmq_f64(self.kept_max, kept_encoded);
            self.all_min = vminnmq_f64(self.all_min, encoded);
            self.all_max = vmaxnmq_f64(self.all_max, encoded);
            veorq_u64(kept, ones)
        }
    }

    /// Scores the next eight values.
    #[inline(always)]
    unsafe fn score(&mut self, values: &[f64; 8], scaled: &[f64; 8], scale: Scale) {
        // SAFETY: NEON is enabled for the target, and each array holds the four registers loaded.
        unsafe {
            for pair in 0..4 {
                let value = vld1q_f64(values.as_ptr().add(pair * 2));
                let scaled = vld1q_f64(scaled.as_ptr().add(pair * 2));
                let missed = self.score_register(value, scaled, scale);
                // A missed lane is all ones, which is minus one.
                self.patches = vsubq_u64(self.patches, missed);
            }
        }
    }

    /// Scores values two at a time, a register for each pair.
    #[inline(always)]
    unsafe fn score_pairs(&mut self, values: &[[f64; 2]], scaled: &[[f64; 2]], scale: Scale) {
        // SAFETY: NEON is enabled for the target, and each array holds the register loaded.
        unsafe {
            for (pair, scaled_pair) in values.iter().zip(scaled) {
                let value = vld1q_f64(pair.as_ptr());
                let scaled = vld1q_f64(scaled_pair.as_ptr());
                let missed = self.score_register(value, scaled, scale);
                self.patches = vsubq_u64(self.patches, missed);
            }
        }
    }

    /// The bounds so far, with the lanes folded together.
    #[inline(always)]
    unsafe fn seen(&self) -> Seen {
        // SAFETY: NEON is enabled for the target.
        unsafe {
            let fold = |min: float64x2_t, max: float64x2_t| {
                let (min, max) = (vminnmvq_f64(min), vmaxnmvq_f64(max));
                (!min.is_nan()).then_some((min, max))
            };
            Seen {
                kept: fold(self.kept_min, self.kept_max),
                all: fold(self.all_min, self.all_max),
                patches: vaddvq_u64(self.patches) as usize,
            }
        }
    }
}
