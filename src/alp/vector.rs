//! What the vectorized `f64` pair scorers have in common: the multipliers of a pair, the bounds a
//! kernel folds its lanes into, and the sizes those bounds give.
//!
//! Each kernel drives its own loop over a pair's sample. How often a bound is worth checking and
//! how the values past the last whole chunk are best scored depend on what a fold and a chunk
//! cost in that instruction set, so nothing about the loop is shared. Every kernel is exact: the
//! result of a pair is the one [`super::estimate_scaled`] computes.
//!
//! Encoded values are kept as `f64` holding the integer `rounded as i64` would give. Every such
//! integer below `2^63` is exact in `f64`, and `i64::MAX` becomes `2^63`, which orders the same as
//! `i64::MAX` and converts back to it, so a range held in `f64` has the bit width the `i64` range
//! has.

use super::{ALPFloat, Exponents, encoded_bytes_for_range, patch_bytes};

/// The multipliers of one pair.
#[derive(Clone, Copy)]
pub(super) struct Scale {
    pub(super) inverse_f: f64,
    pub(super) power_f: f64,
    pub(super) inverse_e: f64,
}

impl Scale {
    #[inline(always)]
    pub(super) fn of(exponents: Exponents) -> Self {
        Self {
            inverse_f: f64::IF10[exponents.f as usize],
            power_f: f64::F10[exponents.f as usize],
            inverse_e: f64::IF10[exponents.e as usize],
        }
    }
}

/// A range of encoded values, `None` until a value is seen.
pub(super) type Range = Option<(f64, f64)>;

/// What the scoring of one pair has seen so far.
pub(super) struct Seen {
    /// The range of the values that round-trip.
    pub(super) kept: Range,
    /// The range of every value, round-tripping or not.
    pub(super) all: Range,
    pub(super) patches: usize,
}

#[inline(always)]
fn bytes(len: usize, range: Range) -> usize {
    encoded_bytes_for_range(len, range.map(|(min, max)| (min as i64, max as i64)))
}

impl Seen {
    /// The size a pair of `len` values cannot come in under, whatever the values still to be
    /// scored are. The final range includes the kept values seen so far, and the patch count only
    /// grows.
    #[inline(always)]
    pub(super) fn lower_bound(&self, len: usize) -> usize {
        let range = self.kept.map_or(0, |kept| bytes(len, Some(kept)));
        range + self.patches * patch_bytes::<f64>()
    }

    /// The exact size of a pair of `len` values, once all of them are scored.
    #[inline(always)]
    pub(super) fn size(&self, len: usize) -> usize {
        // `encode` fills patched slots within the kept range, unless every value is patched, in
        // which case it is the range of all of them.
        let range = if self.patches == len {
            self.all
        } else {
            self.kept
        };
        bytes(len, range) + self.patches * patch_bytes::<f64>()
    }
}
