#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
mod vector;

use crate::sample::SamplePlan;
use itertools::Itertools;
use num_traits::{CheckedSub, Float, PrimInt, ToPrimitive};
use std::fmt::{Display, Formatter};
use std::mem::{MaybeUninit, size_of, transmute, transmute_copy};

/// Maximum number of values examined per candidate exponent pair.
const SAMPLE_SIZE: usize = 64;
const SAMPLE_BLOCK: usize = 8;
/// Values scored before the first range check of a pair.
const EARLY_CHECK: usize = 4;

/// The number of values encoded per chunk.
///
/// [`ALPFloat::encode`] processes its input in chunks of this size and emits one entry per chunk
/// into the returned chunk offsets, allowing consumers to find the patches belonging to a chunk
/// without scanning the whole patch index.
pub const ENCODE_CHUNK_SIZE: usize = 1024;

/// The pair of powers of ten a value is scaled by.
///
/// Encoding computes `round(v * 10^e / 10^f)` and decoding undoes it, so the encoded integer keeps
/// `e - f` decimal digits of the original value. Splitting the scale in two is what lets ALP hold
/// values that need a large `10^e` to become integral without inflating the integers it emits.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Exponents {
    /// Power of ten the value is multiplied by before it is rounded to an integer.
    pub e: u8,
    /// Power of ten the value is divided by before it is rounded, undoing part of `e`.
    pub f: u8,
}

impl Display for Exponents {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "e: {}, f: {}", self.e, self.f)
    }
}

/// Scores one exponent pair of a sample: the values, the same values multiplied by `10^e`, the
/// pair, the limit and whether a tie with the limit loses. See [`estimate_scaled`].
type PairScorer<T> = fn(&[T], &[T], Exponents, usize, bool) -> Option<usize>;

/// The fewest sampled values for which the search uses a vectorized pair scorer.
///
/// On a short input the scalar path stops a pair after fewer values than a kernel that checks its
/// bound once per chunk of eight, and the kernel's setup per pair is not paid back. At 24 values
/// and above the AVX2 kernel was not slower than the scalar path on x86-64, with or without a
/// hint, for decimal and integer inputs. The NEON kernel uses the same value.
const PAIR_SCORER_MIN_LEN: usize = 24;

mod private {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    use super::Exponents;
    use super::PairScorer;

    pub trait Sealed: Sized {
        /// A vectorized replacement for the scalar scoring of a pair that returns the same
        /// results, if this type has one and the CPU supports it.
        ///
        /// This is a hook on the sealed trait, not a cast of the slice, so that only the type a
        /// kernel is written for ever reaches it. The search asks once and keeps the answer, so
        /// that CPU detection is not repeated for every pair.
        fn pair_scorer() -> Option<PairScorer<Self>> {
            None
        }

        /// Searches the pairs over `sample` with this type's vectorized scorer inside a function
        /// that has the scorer's instructions enabled, if the type has such a function and the
        /// CPU supports it.
        ///
        /// A scorer whose instructions the build does not enable everywhere cannot be inlined
        /// into the search, and is then a call for every pair. Inside such a function it can
        /// be. A build that enables them everywhere has no need of the function and no such
        /// search.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn search_vectorized(_sample: &[Self], _hint: Option<Exponents>) -> Option<Exponents> {
            None
        }
    }

    impl Sealed for f32 {}

    impl Sealed for f64 {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn search_vectorized(sample: &[f64], hint: Option<Exponents>) -> Option<Exponents> {
            std::arch::is_x86_feature_detected!("avx2").then(|| {
                // SAFETY: the CPU supports AVX2.
                unsafe { super::avx2::search(sample, hint) }
            })
        }

        fn pair_scorer() -> Option<PairScorer<Self>> {
            #[cfg(target_arch = "x86_64")]
            {
                let score: PairScorer<f64> = |values, scaled, exponents, limit, tie_loses| {
                    // SAFETY: the scorer is handed out only if the CPU supports AVX2.
                    unsafe { super::avx2::score_pair(values, scaled, exponents, limit, tie_loses) }
                };
                std::arch::is_x86_feature_detected!("avx2").then_some(score)
            }
            // Miri does not support the saturating vector conversion the kernel uses.
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            {
                Some(super::neon::score_pair)
            }
            #[cfg(not(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon", not(miri))
            )))]
            {
                None
            }
        }
    }
}

/// Encodes an array of floating-point values, finding the best exponents if they are not provided.
///
/// Returns the exponents, the encoded values, the positions and values of the exceptions, and the
/// offset into the exception positions at which each [`ENCODE_CHUNK_SIZE`] chunk begins.
#[inline]
#[allow(clippy::type_complexity)]
pub fn encode<F: ALPFloat>(
    values: &[F],
    exponents: Option<Exponents>,
) -> (Exponents, Vec<F::ALPInt>, Vec<u64>, Vec<F>, Vec<u64>) {
    F::encode(values, exponents)
}

/// Encodes an array of floating-point values into a buffer owned by the caller.
///
/// See [`ALPFloat::encode_into`]. Prefer this over [`encode`] when the encoded values should live
/// in your own buffer, for instance because you intend to decode them in place later.
#[inline]
pub fn encode_into<F: ALPFloat>(
    values: &[F],
    exponents: Option<Exponents>,
    encoded: &mut [MaybeUninit<F::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<F>,
    chunk_offsets: &mut Vec<u64>,
) -> Exponents {
    F::encode_into(
        values,
        exponents,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
    )
}

/// Finds the best exponent pair for a given set of values, trying to minimize the number of
/// exceptions.
#[inline]
pub fn find_best_exponents<F: ALPFloat>(values: &[F]) -> Exponents {
    F::find_best_exponents(values)
}

/// Finds the same exponent pair as [`find_best_exponents`], faster when `hint` is a good guess.
///
/// Callers that encode a column block by block can pass the exponents of the previous block. When
/// the column's values keep the same number of decimals, those would usually be the best ones for
/// the next block too. Scoring the hint first sets a tight bound early, so most other pairs stop
/// after a few values. The result is the same with any hint,
/// including a wrong or invalid one (`e` out of range, or `f` above `e`), which is ignored.
#[inline]
pub fn find_best_exponents_with_hint<F: ALPFloat>(values: &[F], hint: Exponents) -> Exponents {
    F::find_best_exponents_with_hint(values, hint)
}

/// Encodes a single value, returning `None` if it does not round-trip under `exponents`.
#[inline]
pub fn encode_single<F: ALPFloat>(value: F, exponents: Exponents) -> Option<F::ALPInt> {
    F::encode_single(value, exponents)
}

/// Decodes an integer value to its matching floating-point representation given the same exponents.
#[inline]
pub fn decode_single<F: ALPFloat>(encoded: F::ALPInt, exponents: Exponents) -> F {
    F::decode_single(encoded, exponents)
}

/// Decodes a slice of encoded values into a newly allocated vector.
#[inline]
pub fn decode<F: ALPFloat>(encoded: &[F::ALPInt], exponents: Exponents) -> Vec<F> {
    F::decode(encoded, exponents)
}

/// Decodes a slice of encoded values into the provided output slice.
///
/// # Panics
///
/// Panics if `encoded` and `output` have different lengths.
#[inline]
pub fn decode_into<F: ALPFloat>(encoded: &[F::ALPInt], exponents: Exponents, output: &mut [F]) {
    F::decode_into(encoded, exponents, output)
}

/// Decodes a slice of encoded values in-place, reinterpreting it as a slice of floats.
#[inline]
pub fn decode_slice_inplace<F: ALPFloat>(encoded: &mut [F::ALPInt], exponents: Exponents) {
    F::decode_slice_inplace(encoded, exponents)
}

/// Encodes a single value without checking that it round-trips.
///
/// The returned value might decode to a different value than the one passed in. Use
/// [`encode_single`] for the checked version.
#[inline]
pub fn encode_single_unchecked<F: ALPFloat>(value: F, exponents: Exponents) -> F::ALPInt {
    F::encode_single_unchecked(value, exponents)
}

/// Widens a running `(min, max)` bound to include `value`, seeding it on the first value.
#[inline]
fn update_bounds<I: Ord + Copy>(bounds: &mut Option<(I, I)>, value: I) {
    *bounds = Some(bounds.map_or((value, value), |(min, max)| {
        (min.min(value), max.max(value))
    }));
}

/// Main trait for classic-ALP encodable floating-point numbers.
///
/// We limit this to the IEEE 754 single-precision (`f32`) and double-precision
/// (`f64`) floating-point types.
pub trait ALPFloat: private::Sealed + Float + Display + 'static {
    /// The signed integer type of the same width, which values of this type encode to.
    type ALPInt: PrimInt + Display + ToPrimitive;

    /// Number of fractional (mantissa) bits the type holds.
    const FRACTIONAL_BITS: u8;
    /// Exclusive upper bound on the exponents [`Self::find_best_exponents`] tries, set by the
    /// largest power of ten [`Self::ALPInt`] can hold.
    const MAX_EXPONENT: u8;
    /// The value [`Self::fast_round`] adds and subtracts to round without branching: the smallest
    /// magnitude above which the type holds no fractional part at all.
    const SWEET: Self;
    /// Powers of ten, `10^i` at index `i`.
    const F10: &'static [Self];
    /// Inverse powers of ten, `10^-i` at index `i`.
    const IF10: &'static [Self];

    /// Rounds to the nearest floating integer by shifting in and out of the low precision range.
    #[inline]
    fn fast_round(self) -> Self {
        (self + Self::SWEET) - Self::SWEET
    }

    /// Casts the primitive float to the target integer type, equivalent to calling `as`.
    fn as_int(self) -> Self::ALPInt;

    /// Converts from the integer type back to the float type using `as`.
    fn from_int(n: Self::ALPInt) -> Self;

    /// Compares bit-wise, so that `NaN`s and signed zeros are distinct values.
    fn is_eq(self, other: Self) -> bool;

    /// Finds the exponent pair with the smallest estimated encoded size.
    ///
    /// Large inputs are sampled in evenly spread contiguous runs to bound search cost.
    #[inline]
    fn find_best_exponents(values: &[Self]) -> Exponents {
        search_exponents(values, None)
    }

    /// Finds the same pair as [`Self::find_best_exponents`], scoring `hint` before the others.
    #[inline]
    fn find_best_exponents_with_hint(values: &[Self], hint: Exponents) -> Exponents {
        search_exponents(values, Some(hint))
    }

    /// Estimates the encoded size of `values` under `exponents`, matching a full
    /// [`Self::encode`] plus [`Self::estimate_encoded_size`] but without the per-candidate
    /// allocations.
    fn estimate_encoded_size_for_exponents(values: &[Self], exponents: Exponents) -> usize {
        estimate_encoded_size_within(values, exponents, usize::MAX)
            .expect("an unbounded estimate always completes")
    }

    /// Estimates the bytes `encoded` and `patches` occupy once cascaded, assuming the encoded
    /// values get a frame of reference and are bit-packed, and the patches are stored as they are.
    #[inline]
    fn estimate_encoded_size(encoded: &[Self::ALPInt], patches: &[Self]) -> usize {
        let bits_per_encoded = encoded
            .iter()
            .minmax()
            .into_option()
            // Estimate the bits per encoded value, assuming frame-of-reference plus
            // bit-packing without patches.
            .and_then(|(min, max)| max.checked_sub(min))
            .and_then(|range_size: <Self as ALPFloat>::ALPInt| range_size.to_u64())
            .and_then(|range_size| {
                range_size
                    .checked_ilog2()
                    .map(|bits| (bits + 1) as usize)
                    .or(Some(0))
            })
            .unwrap_or(size_of::<Self::ALPInt>() * 8);

        let encoded_bytes = (encoded.len() * bits_per_encoded).div_ceil(8);
        encoded_bytes + patches.len() * patch_bytes::<Self>()
    }

    /// Encodes `values`, finding the best exponents if they are not provided.
    ///
    /// Returns the exponents, the encoded values, the positions and values of the exceptions, and
    /// the offset into the exception positions at which each [`ENCODE_CHUNK_SIZE`] chunk begins.
    ///
    /// Use [`Self::encode_into`] if the encoded values should land in a buffer you own, which is
    /// what you want if you intend to decode them in place later.
    #[allow(clippy::type_complexity)]
    fn encode(
        values: &[Self],
        exponents: Option<Exponents>,
    ) -> (Exponents, Vec<Self::ALPInt>, Vec<u64>, Vec<Self>, Vec<u64>) {
        let mut encoded_output = Vec::with_capacity(values.len());

        // Estimate capacity to be one patch per 32 values.
        let mut patch_indices = Vec::with_capacity(values.len() / 32);
        let mut patch_values = Vec::with_capacity(values.len() / 32);

        // There's exactly one offset per chunk.
        let mut chunk_offsets = Vec::with_capacity(values.len().div_ceil(ENCODE_CHUNK_SIZE));

        let exp = Self::encode_into(
            values,
            exponents,
            &mut encoded_output.spare_capacity_mut()[..values.len()],
            &mut patch_indices,
            &mut patch_values,
            &mut chunk_offsets,
        );

        // SAFETY: `encode_into` initializes exactly `values.len()` elements.
        unsafe { encoded_output.set_len(values.len()) };

        (
            exp,
            encoded_output,
            patch_indices,
            patch_values,
            chunk_offsets,
        )
    }

    /// Encodes `values` into an output buffer owned by the caller, returning the exponents used.
    ///
    /// `encoded` must hold exactly `values.len()` elements, all of which are initialized on
    /// return. The exception positions and values, plus one offset into the exception positions
    /// per [`ENCODE_CHUNK_SIZE`] chunk, are appended to the three vectors, which must start empty.
    ///
    /// This exists so that the encoded values can be written straight into a buffer the caller
    /// controls (an arena, an aligned buffer, or anything else it will later decode in place),
    /// rather than into a `Vec` that has to be adopted or copied afterwards.
    ///
    /// # Panics
    ///
    /// Panics if `encoded` is not the same length as `values`, or if any of `patch_indices`,
    /// `patch_values` or `chunk_offsets` is non-empty.
    #[inline]
    fn encode_into(
        values: &[Self],
        exponents: Option<Exponents>,
        encoded: &mut [MaybeUninit<Self::ALPInt>],
        patch_indices: &mut Vec<u64>,
        patch_values: &mut Vec<Self>,
        chunk_offsets: &mut Vec<u64>,
    ) -> Exponents {
        assert_eq!(
            encoded.len(),
            values.len(),
            "encode_into: output buffer must hold exactly one element per value"
        );
        assert!(
            patch_indices.is_empty() && patch_values.is_empty() && chunk_offsets.is_empty(),
            "encode_into: patch and chunk offset outputs must start empty"
        );

        let exp = exponents.unwrap_or_else(|| Self::find_best_exponents(values));
        let mut fill_value: Option<Self::ALPInt> = None;

        // This is intentionally branchless.
        for (chunk_idx, chunk) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
            chunk_offsets.push(patch_indices.len() as u64);
            encode_chunk_unchecked(
                chunk,
                chunk_idx * ENCODE_CHUNK_SIZE,
                exp,
                encoded,
                patch_indices,
                patch_values,
                &mut fill_value,
            );
        }

        exp
    }

    /// Encodes a single value, rounding up instead of to the nearest integer.
    #[inline]
    fn encode_above(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .ceil()
            .as_int()
    }

    /// Encodes a single value, rounding down instead of to the nearest integer.
    #[inline]
    fn encode_below(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .floor()
            .as_int()
    }

    /// Encodes a single value, returning `None` if it does not round-trip under `exponents`.
    #[inline]
    fn encode_single(value: Self, exponents: Exponents) -> Option<Self::ALPInt> {
        let encoded = Self::encode_single_unchecked(value, exponents);
        let decoded = Self::decode_single(encoded, exponents);
        if decoded.is_eq(value) {
            return Some(encoded);
        }
        None
    }

    /// Decodes `encoded` into a newly allocated vector.
    #[inline]
    fn decode(encoded: &[Self::ALPInt], exponents: Exponents) -> Vec<Self> {
        encoded
            .iter()
            .map(move |encoded| Self::decode_single(*encoded, exponents))
            .collect()
    }

    /// Decodes `encoded` into `output`.
    ///
    /// # Panics
    ///
    /// Panics if `encoded` and `output` have different lengths.
    #[inline]
    fn decode_into(encoded: &[Self::ALPInt], exponents: Exponents, output: &mut [Self]) {
        assert_eq!(encoded.len(), output.len());

        for i in 0..encoded.len() {
            output[i] = Self::decode_single(encoded[i], exponents)
        }
    }

    /// Decodes `encoded` in-place, reinterpreting the slice as floats of the same width.
    #[inline]
    fn decode_slice_inplace(encoded: &mut [Self::ALPInt], exponents: Exponents) {
        // SAFETY: `Self` and `Self::ALPInt` have the same size and alignment (f32/i32, f64/i64),
        // and every bit pattern is valid for both.
        let decoded: &mut [Self] = unsafe { transmute(encoded) };
        decoded.iter_mut().for_each(|v| {
            // SAFETY: as above, we're reading back the integer we have not yet overwritten.
            *v = Self::decode_single(
                unsafe { transmute_copy::<Self, Self::ALPInt>(v) },
                exponents,
            )
        })
    }

    /// Decodes a single value, undoing the scaling `exponents` applied.
    #[inline]
    fn decode_single(encoded: Self::ALPInt, exponents: Exponents) -> Self {
        Self::from_int(encoded) * Self::F10[exponents.f as usize] * Self::IF10[exponents.e as usize]
    }

    /// Encodes a single value without checking that it round-trips.
    ///
    /// The returned value might decode to a different value than the one passed in. Use
    /// [`Self::encode_single`] for the checked version.
    #[inline]
    fn encode_single_unchecked(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .fast_round()
            .as_int()
    }
}

// Chunking keeps patch positions within `u16`.
const fn patch_bytes<T>() -> usize {
    size_of::<T>() + size_of::<u16>()
}

/// Bytes needed for a frame-of-reference encoded range, before exceptions.
#[inline]
fn encoded_bytes_for_range<I: PrimInt + ToPrimitive>(len: usize, bounds: Option<(I, I)>) -> usize {
    let bits = bounds
        .and_then(|(min, max)| max.checked_sub(&min))
        .and_then(|range| range.to_u64())
        .and_then(|range| {
            range
                .checked_ilog2()
                .map(|bits| bits as usize + 1)
                .or(Some(0))
        })
        .unwrap_or(size_of::<I>() * 8);
    (len * bits).div_ceil(8)
}

/// Copies the values `plan` selects into an array on the stack and returns it with the count.
///
/// For an input longer than [`SAMPLE_SIZE`] the plan has several equal runs. They are interleaved,
/// so each chunk of eight scored by [`estimate_scaled`] holds one value from every run instead of
/// one run's neighbours. Neighbouring values tend to encode close together, which would make the
/// first range check see a narrow range and bound nothing. A shorter input is one run and keeps its
/// order. The pair's size does not depend on the order.
#[inline]
fn gather_interleaved<T: ALPFloat>(values: &[T], plan: &SamplePlan) -> ([T; SAMPLE_SIZE], usize) {
    let mut sample = [T::zero(); SAMPLE_SIZE];
    let runs = plan.ranges().len();
    debug_assert!(
        plan.ranges()
            .windows(2)
            .all(|pair| pair[0].len() == pair[1].len()),
        "slot `offset * runs + run` needs runs of equal length"
    );
    for (run, range) in plan.ranges().iter().enumerate() {
        for (offset, &value) in values[range.clone()].iter().enumerate() {
            sample[offset * runs + run] = value;
        }
    }
    (sample, plan.count())
}

/// The search behind [`ALPFloat::find_best_exponents`] and
/// [`ALPFloat::find_best_exponents_with_hint`].
///
/// A `hint` that is the identity pair or out of range is ignored. The identity pair is always
/// scored first, and any other pair outside the candidate set, `e` below [`ALPFloat::MAX_EXPONENT`]
/// and `f` at most `e`, could win although the search never returns it.
fn search_exponents<T: ALPFloat>(values: &[T], hint: Option<Exponents>) -> Exponents {
    search_exponents_with(values, hint, T::pair_scorer(), PAIR_SCORER_MIN_LEN)
}

/// [`search_exponents`] with the pair scorer given, `None` for the scalar path, and the fewest
/// sampled values the scorer is used for.
///
/// Each path gets its own copy of the search, so that the scalar path pays nothing for the choice.
/// A type with its own vectorized search function runs the scorer there instead.
fn search_exponents_with<T: ALPFloat>(
    values: &[T],
    hint: Option<Exponents>,
    scorer: Option<PairScorer<T>>,
    scorer_min_len: usize,
) -> Exponents {
    let plan = SamplePlan::subsample(values.len(), SAMPLE_SIZE, SAMPLE_BLOCK);
    let (sample, len) = gather_interleaved(values, &plan);
    let sample = distinct_prefix(&sample[..len]);
    match scorer.filter(|_| sample.len() >= scorer_min_len) {
        Some(score) => {
            // Only such a build has the function, and no other build compiles this.
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if let Some(exponents) = T::search_vectorized(sample, hint) {
                return exponents;
            }
            search_sample(sample, hint, score)
        }
        None => search_sample(sample, hint, estimate_scaled::<T>),
    }
}

/// The first value alone if every value of `sample` has the same bits, and all of `sample`
/// otherwise.
///
/// When the values are all the same, a pair either encodes every one of them or none. Its size
/// is then zero, or the exception bytes of one value times the count, so the pairs compare and
/// tie the same way on one value as on all of them, and the search finds the same pair.
#[inline]
fn distinct_prefix<T: ALPFloat>(sample: &[T]) -> &[T] {
    match sample.split_first() {
        Some((&first, rest)) if rest.iter().all(|value| value.is_eq(first)) => &sample[..1],
        _ => sample,
    }
}

/// Searches the pairs over `sample`, which holds at most [`SAMPLE_SIZE`] values.
///
/// Where the AVX2 search has a function of its own, this is always inlined, so that the copy in
/// that function is compiled with AVX2. No other build is told how to inline it.
#[cfg_attr(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    inline(always)
)]
fn search_sample<T: ALPFloat>(
    sample: &[T],
    hint: Option<Exponents>,
    score: impl Fn(&[T], &[T], Exponents, usize, bool) -> Option<usize>,
) -> Exponents {
    let hint = hint.filter(|h| h.e < T::MAX_EXPONENT && h.f <= h.e && h.e != 0);
    // `sample[i] * 10^e`, which every pair with the same `e` shares. `consider` is never called
    // with `e == 0`, so its first call fills this.
    let mut scaled = [T::zero(); SAMPLE_SIZE];
    let scaled = &mut scaled[..sample.len()];
    let mut scaled_e = 0;

    let mut best_exp = Exponents { e: 0, f: 0 };
    // Scaling by 10^0 is exact, so the sample stands in for its own scaled copy.
    let mut best_nbytes = score(sample, sample, best_exp, usize::MAX, false)
        .expect("an unbounded estimate always completes");

    let mut consider = |exp: Exponents| {
        if scaled_e != exp.e {
            let power = T::F10[exp.e as usize];
            for (scaled, &value) in scaled.iter_mut().zip(sample) {
                *scaled = value * power;
            }
            scaled_e = exp.e;
        }
        let digits = exp.e - exp.f;
        let best_digits = best_exp.e - best_exp.f;
        // Break size ties by fewer retained decimal digits, then the identity
        // candidate (e=f=0), otherwise the largest exponent.
        let wins_tie = digits < best_digits
            || (digits == best_digits && best_exp.e != 0 && exp.e > best_exp.e);
        let Some(size) = score(sample, scaled, exp, best_nbytes, !wins_tie) else {
            return;
        };
        if size < best_nbytes || (size == best_nbytes && wins_tie) {
            best_nbytes = size;
            best_exp = exp;
        }
    };

    // The pair that wins is the minimum of a strict total order over pairs: size, then fewer
    // digits, then the identity pair, then the larger `e`. Two distinct pairs never compare
    // equal, because the same digits and `e` mean the same `f`. A pair is skipped only when it
    // cannot beat the best pair seen so far, so the minimum does not depend on the visiting order
    // and the hint only changes how soon the bound is tight.
    if let Some(hint) = hint {
        consider(hint);
    }

    // Common decimal data often works with f=0 and a small exponent. Score these
    // first to establish a useful bound before visiting the rest of the same space.
    for e in 1..T::MAX_EXPONENT {
        let exp = Exponents { e, f: 0 };
        if hint != Some(exp) {
            consider(exp);
        }
    }
    for e in (1..T::MAX_EXPONENT).rev() {
        for f in 1..=e {
            let exp = Exponents { e, f };
            if hint != Some(exp) {
                consider(exp);
            }
        }
    }

    best_exp
}

/// Returns the exact estimate, or `None` once a lower bound exceeds `limit`.
/// Candidates that could tie the limit must still be scored for exponent tie-breaking.
#[inline]
fn estimate_encoded_size_within<T: ALPFloat>(
    values: &[T],
    exponents: Exponents,
    limit: usize,
) -> Option<usize> {
    let mut tally = Tally::<T> {
        kept: None,
        patch_count: 0,
    };

    let power = T::F10[exponents.e as usize];
    let (chunks, remainder) = values.as_chunks::<8>();
    for chunk in chunks {
        tally.score(chunk, &chunk.map(|value| value * power), exponents, limit)?;
        // Check after each full chunk to avoid paying for range scoring at every sample.
        if tally.exceeds(values.len(), limit, false) {
            return None;
        }
    }
    let mut scaled = [T::zero(); 8];
    let scaled = &mut scaled[..remainder.len()];
    for (scaled, &value) in scaled.iter_mut().zip(remainder) {
        *scaled = value * power;
    }
    tally.score(remainder, scaled, exponents, limit)?;

    Some(tally.size(values.len(), || {
        let mut all = None;
        for &value in values {
            update_bounds(&mut all, T::encode_single_unchecked(value, exponents));
        }
        all
    }))
}

/// [`estimate_encoded_size_within`] for the search, which has `scaled`, the values already
/// multiplied by `10^e`, so that the pairs sharing an `e` can reuse one scaling.
///
/// With `tie_loses` set the pair would lose a tie at `limit`, so it also returns `None` as soon as
/// its size is known to reach `limit`, not only once it exceeds it.
#[inline]
fn estimate_scaled<T: ALPFloat>(
    values: &[T],
    scaled: &[T],
    exponents: Exponents,
    limit: usize,
    tie_loses: bool,
) -> Option<usize> {
    debug_assert_eq!(values.len(), scaled.len());
    let mut tally = Tally::<T> {
        kept: None,
        patch_count: 0,
    };

    let (chunks, remainder) = values.as_chunks::<8>();
    let (scaled_chunks, scaled_remainder) = scaled.as_chunks::<8>();
    for (n, (chunk, scaled)) in chunks.iter().zip(scaled_chunks).enumerate() {
        if n == 0 {
            // A pair that cannot win is usually clear after a few values, and this saves the
            // rest of the first chunk.
            let (head, tail) = chunk.split_at(EARLY_CHECK);
            let (scaled_head, scaled_tail) = scaled.split_at(EARLY_CHECK);
            tally.score(head, scaled_head, exponents, limit)?;
            if tally.exceeds(values.len(), limit, tie_loses) {
                return None;
            }
            tally.score(tail, scaled_tail, exponents, limit)?;
        } else {
            tally.score(chunk, scaled, exponents, limit)?;
        }
        // Check after each full chunk to avoid paying for range scoring at every sample.
        if tally.exceeds(values.len(), limit, tie_loses) {
            return None;
        }
    }
    tally.score(remainder, scaled_remainder, exponents, limit)?;

    // When every value is an exception, they alone cost this much, whatever the range turns out
    // to be.
    if tie_loses
        && tally.patch_count == values.len()
        && tally.patch_count * patch_bytes::<T>() == limit
    {
        return None;
    }
    Some(tally.size(values.len(), || {
        let inverse = T::IF10[exponents.f as usize];
        let mut all = None;
        for &scaled in scaled {
            update_bounds(&mut all, (scaled * inverse).fast_round().as_int());
        }
        all
    }))
}

/// The running state of scoring one pair over the sample.
struct Tally<T: ALPFloat> {
    kept: Option<(T::ALPInt, T::ALPInt)>,
    patch_count: usize,
}

impl<T: ALPFloat> Tally<T> {
    /// Scores `values`, given each of them multiplied by `10^e` in `scaled`, returning `None`
    /// once the exceptions alone cost more than `limit`.
    ///
    /// Multiplying by `10^-f` afterwards rounds exactly as [`ALPFloat::encode_single_unchecked`]
    /// does, which multiplies by `10^e` first and `10^-f` second.
    #[inline(always)]
    fn score(
        &mut self,
        values: &[T],
        scaled: &[T],
        exponents: Exponents,
        limit: usize,
    ) -> Option<()> {
        let inverse = T::IF10[exponents.f as usize];
        for (&value, &scaled) in values.iter().zip(scaled) {
            let encoded = (scaled * inverse).fast_round().as_int();
            if T::decode_single(encoded, exponents).is_eq(value) {
                update_bounds(&mut self.kept, encoded);
            } else {
                self.patch_count += 1;
                if self.patch_count * patch_bytes::<T>() > limit {
                    return None;
                }
            }
        }
        Some(())
    }

    /// Whether the final size must exceed `limit`, or reach it when `tie_loses`. Once any value
    /// round-trips, the final range includes all kept values seen so far. Its bit width and the
    /// patch count can only grow.
    #[inline(always)]
    fn exceeds(&self, len: usize, limit: usize, tie_loses: bool) -> bool {
        if limit == usize::MAX || self.kept.is_none() {
            return false;
        }
        let bound = encoded_bytes_for_range(len, self.kept) + self.patch_count * patch_bytes::<T>();
        bound > limit || (tie_loses && bound == limit)
    }

    /// The exact size of a pair of `len` values, once all of them are scored. `all` computes the
    /// range of every encoded value, kept or not.
    ///
    /// `encode` fills patched slots within the kept range, unless every value is patched, which
    /// is rare enough to take that range in a second pass instead of tracking it for every value.
    #[inline(always)]
    fn size(&self, len: usize, all: impl FnOnce() -> Option<(T::ALPInt, T::ALPInt)>) -> usize {
        let range = if self.patch_count == len {
            all()
        } else {
            self.kept
        };
        encoded_bytes_for_range(len, range) + self.patch_count * patch_bytes::<T>()
    }
}

/// Encodes one chunk into `encoded_output`, which covers the whole array: elements before
/// `num_prev_encoded` are already initialized, this chunk initializes the next `chunk.len()`.
#[inline]
fn encode_chunk_unchecked<T: ALPFloat>(
    chunk: &[T],
    num_prev_encoded: usize,
    exp: Exponents,
    encoded_output: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    fill_value: &mut Option<T::ALPInt>,
) {
    let num_prev_patches = patch_indices.len();
    assert_eq!(patch_indices.len(), patch_values.len());
    let has_filled = fill_value.is_some();

    // Encode the chunk, counting the number of patches.
    let mut chunk_patch_count = 0;
    for (output, &v) in encoded_output[num_prev_encoded..][..chunk.len()]
        .iter_mut()
        .zip(chunk)
    {
        let encoded = T::encode_single_unchecked(v, exp);
        let decoded = T::decode_single(encoded, exp);
        let neq = !decoded.is_eq(v) as usize;
        chunk_patch_count += neq;
        output.write(encoded);
    }
    let chunk_patch_count = chunk_patch_count; // immutable hereafter

    let encoded_len = num_prev_encoded + chunk.len();
    // SAFETY: every element below `encoded_len` has been initialized, by this call for the values
    // of this chunk and by the preceding calls for everything before it.
    let encoded_output: &mut [T::ALPInt] = unsafe {
        std::slice::from_raw_parts_mut(encoded_output.as_mut_ptr().cast::<T::ALPInt>(), encoded_len)
    };

    if chunk_patch_count > 0 {
        patch_indices.reserve(chunk_patch_count);
        patch_values.reserve(chunk_patch_count);

        // Record the patches in this chunk.
        let patch_indices_mut = patch_indices.spare_capacity_mut();
        let patch_values_mut = patch_values.spare_capacity_mut();
        let chunk_patch_index = if chunk_patch_count == chunk.len() {
            // No need to decode or scan flags when every value is an exception.
            for (offset, ((position, patch), &value)) in patch_indices_mut
                .iter_mut()
                .zip(patch_values_mut.iter_mut())
                .zip(chunk)
                .enumerate()
            {
                position.write((num_prev_encoded + offset) as u64);
                patch.write(value);
            }
            chunk.len()
        } else {
            // Keep float conversion/comparison separate from compaction so LLVM can
            // vectorize it. Unused flags remain zero for a partial final chunk.
            let mut is_exception = [0u8; ENCODE_CHUNK_SIZE];
            for ((&encoded, &value), exception) in encoded_output[num_prev_encoded..encoded_len]
                .iter()
                .zip(chunk)
                .zip(&mut is_exception)
            {
                *exception = u8::from(!T::decode_single(encoded, exp).is_eq(value));
            }
            let mut count = 0;
            let words = &is_exception.as_chunks::<8>().0[..chunk.len().div_ceil(8)];
            for (block, &flags) in words.iter().enumerate() {
                // Each byte is 0 or 1. Treating eight bytes as a word lets us skip
                // clean groups and visit only set bits, in increasing position order.
                let mut mask = u64::from_le_bytes(flags);
                while mask != 0 {
                    let offset = block * 8 + mask.trailing_zeros() as usize / 8;
                    patch_indices_mut[count].write((num_prev_encoded + offset) as u64);
                    patch_values_mut[count].write(chunk[offset]);
                    count += 1;
                    mask &= mask - 1;
                }
            }
            count
        };
        assert_eq!(chunk_patch_index, chunk_patch_count);
        // SAFETY: we just initialized `chunk_patch_count` elements in the spare capacity of both
        // vectors, which we reserved above.
        unsafe {
            patch_indices.set_len(num_prev_patches + chunk_patch_count);
            patch_values.set_len(num_prev_patches + chunk_patch_count);
        }
    }

    // Find the first successfully encoded value, i.e. one that is not patched. This is our fill
    // value for missing values.
    if fill_value.is_none() && (num_prev_encoded + chunk_patch_count < encoded_len) {
        assert_eq!(num_prev_encoded, num_prev_patches);
        for i in num_prev_encoded..encoded_len {
            if i >= patch_indices.len() || patch_indices[i] != i as u64 {
                *fill_value = Some(encoded_output[i]);
                break;
            }
        }
    }

    // Replace the patched values in the encoded array with the fill value, for better downstream
    // compression.
    if let Some(fill_value) = fill_value {
        // Handle the edge case where the first N >= 1 chunks are all patches.
        let start_patch = if !has_filled { 0 } else { num_prev_patches };
        for patch_idx in &patch_indices[start_patch..] {
            encoded_output[*patch_idx as usize] = *fill_value;
        }
    }
}

impl ALPFloat for f32 {
    type ALPInt = i32;
    const FRACTIONAL_BITS: u8 = 23;
    const MAX_EXPONENT: u8 = 10;
    const SWEET: Self =
        (1 << Self::FRACTIONAL_BITS) as Self + (1 << (Self::FRACTIONAL_BITS - 1)) as Self;

    const F10: &'static [Self] = &[
        1.0,
        10.0,
        100.0,
        1000.0,
        10000.0,
        100000.0,
        1000000.0,
        10000000.0,
        100000000.0,
        1000000000.0,
        10000000000.0, // 10^10
    ];
    const IF10: &'static [Self] = &[
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001, // 10^-10
    ];

    #[inline]
    fn as_int(self) -> Self::ALPInt {
        self as _
    }

    #[inline]
    fn from_int(n: Self::ALPInt) -> Self {
        n as _
    }

    #[inline]
    fn is_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl ALPFloat for f64 {
    type ALPInt = i64;
    const FRACTIONAL_BITS: u8 = 52;
    const MAX_EXPONENT: u8 = 18; // 10^18 is the maximum i64
    const SWEET: Self =
        (1u64 << Self::FRACTIONAL_BITS) as Self + (1u64 << (Self::FRACTIONAL_BITS - 1)) as Self;
    const F10: &'static [Self] = &[
        1.0,
        10.0,
        100.0,
        1000.0,
        10000.0,
        100000.0,
        1000000.0,
        10000000.0,
        100000000.0,
        1000000000.0,
        10000000000.0,
        100000000000.0,
        1000000000000.0,
        10000000000000.0,
        100000000000000.0,
        1000000000000000.0,
        10000000000000000.0,
        100000000000000000.0,
        1000000000000000000.0,
        10000000000000000000.0,
        100000000000000000000.0,
        1000000000000000000000.0,
        10000000000000000000000.0,
        100000000000000000000000.0, // 10^23
    ];

    const IF10: &'static [Self] = &[
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001,
        0.00000000001,
        0.000000000001,
        0.0000000000001,
        0.00000000000001,
        0.000000000000001,
        0.0000000000000001,
        0.00000000000000001,
        0.000000000000000001,
        0.0000000000000000001,
        0.00000000000000000001,
        0.000000000000000000001,
        0.0000000000000000000001,
        0.00000000000000000000001, // 10^-23
    ];

    #[inline]
    fn as_int(self) -> Self::ALPInt {
        self as _
    }

    #[inline]
    fn from_int(n: Self::ALPInt) -> Self {
        n as _
    }

    #[inline]
    fn is_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::private::Sealed;
    use super::*;

    // Each candidate's allocation-free size estimate must match a full encode plus estimate.
    fn check_estimate_matches<T: ALPFloat>(values: &[T]) {
        for e in 0..T::MAX_EXPONENT {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let lightweight = T::estimate_encoded_size_for_exponents(values, exp);
                let (_, encoded, _, patches, _) = T::encode(values, Some(exp));
                let full = T::estimate_encoded_size(&encoded, &patches);
                assert_eq!(
                    lightweight,
                    full,
                    "mismatch at e={e}, f={f}, len={}",
                    values.len()
                );
            }
        }
    }

    #[test]
    fn estimate_for_exponents_matches_full_encode() {
        // Clean 2-decimal values (mostly kept), repeating decimals (many patches), large
        // magnitudes, constants, and a single element.
        let mut f64s: Vec<f64> = (0..200).map(|i| i as f64 / 100.0).collect();
        f64s.extend((0..60).map(|i| i as f64 / 7.0));
        f64s.extend([1e17, -1e17, 0.0, 123.0]);
        check_estimate_matches(&f64s);
        check_estimate_matches::<f64>(&[123.456; 5]);
        check_estimate_matches::<f64>(&[42.0]);
        // Every value patches at every exponent -> exercises the all-patched branch.
        check_estimate_matches::<f64>(&[1.0 / 3.0; 8]);

        let mut f32s: Vec<f32> = (0..200).map(|i| i as f32 / 100.0).collect();
        f32s.extend((0..60).map(|i| i as f32 / 7.0));
        f32s.extend([1e9, -1e9, 0.0, 123.0]);
        check_estimate_matches(&f32s);
        check_estimate_matches::<f32>(&[1.0 / 3.0; 8]);
    }

    struct Lcg(u64);

    impl Lcg {
        fn new() -> Self {
            Self(0x517C_C1B7_2722_0A95)
        }

        fn from_seed(seed: u64) -> Self {
            let mut rng = Self(seed ^ 0x517C_C1B7_2722_0A95);
            // Nearby seeds start with correlated states otherwise.
            for _ in 0..4 {
                rng.next_unit();
            }
            rng
        }

        /// A value in `0..n`.
        fn next_below(&mut self, n: usize) -> usize {
            (self.next_unit() * n as f64) as usize
        }

        /// A value in `[0, 1)`.
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn next_decimal(&mut self, magnitude: f64, digits: i32) -> f64 {
            let scale = 10f64.powi(digits);
            (self.next_unit() * magnitude * scale).round() / scale
        }
    }

    /// Exhaustive search without early pruning.
    fn reference_search<T: ALPFloat>(sample: &[T]) -> Exponents {
        let mut best_exp = Exponents { e: 0, f: 0 };
        let mut best_nbytes = T::estimate_encoded_size_for_exponents(sample, best_exp);
        for e in (0..T::MAX_EXPONENT).rev() {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let size = T::estimate_encoded_size_for_exponents(sample, exp);
                if size < best_nbytes {
                    best_nbytes = size;
                    best_exp = exp;
                } else if size == best_nbytes && e - f < best_exp.e - best_exp.f {
                    best_exp = exp;
                }
            }
        }
        best_exp
    }

    #[test]
    fn bounded_search_matches_unbounded_search() {
        let mut rng = Lcg::new();
        let shapes: [Vec<f64>; 6] = [
            (0..SAMPLE_SIZE)
                .map(|_| rng.next_decimal(1000.0, 2))
                .collect(),
            (0..SAMPLE_SIZE).map(|_| rng.next_decimal(1.0, 6)).collect(),
            (0..SAMPLE_SIZE).map(|_| rng.next_unit()).collect(),
            (0..SAMPLE_SIZE)
                .map(|i| rng.next_decimal(100.0, if i % 2 == 0 { 1 } else { 5 }))
                .collect(),
            vec![1.0 / 3.0; SAMPLE_SIZE],
            vec![std::f64::consts::PI, 0.5, -0.0, f64::NAN, 1e17, 2.25],
        ];
        for sample in &shapes {
            assert_eq!(find_best_exponents(sample), reference_search(sample));
            let f32s: Vec<f32> = sample.iter().map(|&v| v as f32).collect();
            assert_eq!(find_best_exponents(&f32s), reference_search(&f32s));
        }
    }

    /// The size of a full encode, which shares no scoring or pruning code with the search.
    fn encoded_size<T: ALPFloat>(sample: &[T], exponents: Exponents) -> usize {
        let (_, encoded, _, patches, _) = T::encode(sample, Some(exponents));
        T::estimate_encoded_size(&encoded, &patches)
    }

    /// The search as of 0.0.6: its candidate order and tie rule with no early exit, so every
    /// pruning shortcut must land on the same pair.
    fn frozen_search<T: ALPFloat>(values: &[T]) -> Exponents {
        let plan = SamplePlan::subsample(values.len(), SAMPLE_SIZE, SAMPLE_BLOCK);
        let sample: Vec<T> = plan.iter(values).copied().collect();

        let mut best_exp = Exponents { e: 0, f: 0 };
        let mut best_nbytes = encoded_size(&sample, best_exp);
        let mut consider = |exp: Exponents| {
            let size = encoded_size(&sample, exp);
            let digits = exp.e - exp.f;
            let best_digits = best_exp.e - best_exp.f;
            if size < best_nbytes
                || (size == best_nbytes
                    && (digits < best_digits
                        || (digits == best_digits && best_exp.e != 0 && exp.e > best_exp.e)))
            {
                best_nbytes = size;
                best_exp = exp;
            }
        };
        for e in 1..T::MAX_EXPONENT {
            consider(Exponents { e, f: 0 });
        }
        for e in (1..T::MAX_EXPONENT).rev() {
            for f in 1..=e {
                consider(Exponents { e, f });
            }
        }
        best_exp
    }

    const SPECIALS: [f64; 18] = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        4.9e-324,
        1e-40,
        9.3e18,
        -9.3e18,
        3e9,
        1e300,
        9_223_372_036_854_775_808.0,
        -9_223_372_036_854_775_808.0,
        2_147_483_648.0,
        -2_147_483_648.0,
    ];

    const KINDS: usize = 18;

    fn decimal(rng: &mut Lcg) -> f64 {
        let magnitude = 10f64.powi(rng.next_below(10) as i32 - 2);
        let digits = rng.next_below(10) as i32;
        rng.next_decimal(magnitude, digits)
    }

    /// Inputs shaped to reach every way a candidate can stop early or tie.
    fn gen_values(rng: &mut Lcg, kind: usize, len: usize) -> Vec<f64> {
        let magnitude = 10f64.powi(rng.next_below(14) as i32 - 3);
        let digits = rng.next_below(10) as i32;
        let signed = |rng: &mut Lcg, v: f64| if rng.next_below(2) == 0 { v } else { -v };
        (0..len)
            .map(|i| match kind {
                0 => rng.next_decimal(magnitude, digits),
                1 => (rng.next_unit() * magnitude).round(),
                2 => rng.next_unit() * magnitude,
                3 => match rng.next_below(4) {
                    0 => decimal(rng),
                    1 => (rng.next_unit() * 1e6).round(),
                    2 => rng.next_unit() * 1e3,
                    _ => SPECIALS[rng.next_below(SPECIALS.len())],
                },
                4 => SPECIALS[rng.next_below(SPECIALS.len())],
                5 if rng.next_below(8) == 0 => SPECIALS[rng.next_below(SPECIALS.len())],
                5 => rng.next_decimal(magnitude, digits),
                // Every value is an exception under every pair.
                6 => [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0][rng.next_below(4)],
                7 => 1.0 / 3.0,
                8 => [0.5, 2.5][rng.next_below(2)],
                9 => (rng.next_below(4) as f64) / 10.0,
                10 => {
                    let v = rng.next_decimal(magnitude, digits);
                    signed(rng, v)
                }
                // Sample runs of 8 differ from each other, and positions inside a run differ.
                11 => rng.next_decimal(100.0, if (i / 8 + i) % 3 == 0 { 7 } else { 1 }),
                12 => 1_700_000_000.0 + i as f64 * 0.001 * (1 + rng.next_below(2)) as f64,
                13 => {
                    if rng.next_below(40) == 0 {
                        1e17 * rng.next_unit()
                    } else {
                        rng.next_decimal(10.0, 2)
                    }
                }
                14 => rng.next_unit() * 1e-300,
                // Repeating fractions never round-trip at a low exponent, so the pairs differ
                // only in the range of values they encode.
                15 => (1 + rng.next_below(20)) as f64 / [3.0, 7.0, 9.0, 11.0][digits as usize % 4],
                16 => 1.0 / (3 + rng.next_below(3)) as f64 * magnitude,
                // Mostly exceptions with a few clean values.
                _ => {
                    if rng.next_below(16) == 0 {
                        rng.next_decimal(10.0, 1)
                    } else {
                        rng.next_unit() * 1e-3 + 1.0 / 3.0
                    }
                }
            })
            .collect()
    }

    fn check_search_matches_frozen<T: ALPFloat>(values: &[T], context: &str) {
        let frozen = frozen_search(values);
        assert_eq!(T::find_best_exponents(values), frozen, "{context}");
        assert_eq!(
            search_exponents_with(values, None, None, 0),
            frozen,
            "scalar path, {context}"
        );
    }

    const SEARCH_LENGTHS: [usize; 18] = [
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 129, 1000, 6000,
    ];

    #[test]
    fn search_matches_frozen_search_on_random_inputs() {
        for kind in 0..KINDS {
            for len in SEARCH_LENGTHS {
                for seed in 0..40u64 {
                    let mut rng =
                        Lcg::from_seed(((kind as u64) << 40) | ((len as u64) << 8) | seed);
                    let values = gen_values(&mut rng, kind, len);
                    let context = format!("kind {kind}, len {len}, seed {seed}");
                    check_search_matches_frozen(&values, &format!("f64, {context}"));
                    let f32s: Vec<f32> = values.iter().map(|&v| v as f32).collect();
                    check_search_matches_frozen(&f32s, &format!("f32, {context}"));
                }
            }
        }
    }

    #[test]
    fn search_matches_frozen_search_on_constant_inputs() {
        let mut rng = Lcg::new();
        let mut values = SPECIALS.to_vec();
        values.extend([0.0, 1.0, 0.1, 123.456, 1.0 / 3.0, 5e-324]);
        values.extend((0..200).map(|_| decimal(&mut rng)));
        for value in values {
            for len in [2, 3, 8, 9, 63, 64, 65, 1000] {
                let context = format!("{len} copies of {value:?}");
                check_search_matches_frozen(&vec![value; len], &format!("f64, {context}"));
                check_search_matches_frozen(&vec![value as f32; len], &format!("f32, {context}"));
                check_hints_do_not_change_the_search(&vec![value; len], &context);
            }
        }
    }

    /// Whether a pair's result keeps it in the running against `limit`.
    fn survives(size: Option<usize>, limit: usize, tie_loses: bool) -> bool {
        size.is_some_and(|size| size < limit || (size == limit && !tie_loses))
    }

    /// The vector kernel of this CPU, if it has one. A CPU that supports AVX2 must have one, so
    /// that the tests below do not quietly compare the scalar path with itself.
    fn kernel() -> Option<PairScorer<f64>> {
        let scorer = f64::pair_scorer();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert!(scorer.is_some(), "AVX2 is available but there is no kernel");
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        assert!(scorer.is_some(), "NEON is enabled but there is no kernel");
        scorer
    }

    /// Holds the vector kernel to the scalar scoring of every pair, for the size and for what
    /// each limit prunes. Does nothing when there is no kernel on this CPU.
    fn check_kernel_matches_scalar(values: &[f64], context: &str) {
        let Some(score) = kernel() else {
            return;
        };
        for e in 0..f64::MAX_EXPONENT {
            let scaled: Vec<f64> = values.iter().map(|&v| v * f64::F10[e as usize]).collect();
            for f in 0..=e {
                let exp = Exponents { e, f };
                let context = format!("{context}, {exp}");
                let exact = estimate_scaled(values, &scaled, exp, usize::MAX, false)
                    .expect("an unbounded estimate always completes");
                assert_eq!(
                    score(values, &scaled, exp, usize::MAX, false),
                    Some(exact),
                    "{context}"
                );
                let limits = [
                    0,
                    exact / 2,
                    exact.saturating_sub(1),
                    exact,
                    exact + 1,
                    exact + 9,
                ];
                for limit in limits {
                    for tie_loses in [false, true] {
                        let scalar = estimate_scaled(values, &scaled, exp, limit, tie_loses);
                        let kernel = score(values, &scaled, exp, limit, tie_loses);
                        let ctx = format!("{context}, limit {limit}, tie_loses {tie_loses}");
                        assert!(kernel.is_none() || kernel == Some(exact), "{ctx}");
                        assert_eq!(
                            survives(kernel, limit, tie_loses),
                            survives(scalar, limit, tie_loses),
                            "{ctx}"
                        );
                        if kernel.is_none() {
                            assert!(!survives(Some(exact), limit, tie_loses), "{ctx}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_scores_every_pair_like_the_scalar_path() {
        for kind in 0..KINDS {
            for len in [0, 1, 7, 8, 9, 16, 23, 33, 64, 65] {
                for seed in 0..3u64 {
                    let mut rng =
                        Lcg::from_seed(((kind as u64) << 40) | ((len as u64) << 8) | seed);
                    let values = gen_values(&mut rng, kind, len);
                    check_kernel_matches_scalar(
                        &values,
                        &format!("kind {kind}, len {len}, seed {seed}"),
                    );
                }
            }
        }
    }

    /// Values that sit on the edges of the conversion the kernel reproduces.
    fn edge_values() -> Vec<f64> {
        let two_pow_63 = 9_223_372_036_854_775_808.0f64;
        let mut pool = vec![
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            4.9e-324,
            -4.9e-324,
            2.2e-310,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.3,
            -0.3,
            1.0 / 3.0,
        ];
        for e in 0..f64::MAX_EXPONENT as usize {
            // Scaled by 10^e these land at, just inside and just beyond +-2^63.
            let at = two_pow_63 / f64::F10[e];
            for v in [
                at,
                at * 0.999,
                at * 1.001,
                at * 2.0,
                f64::from_bits(at.to_bits() + 1),
            ] {
                pool.push(v);
                pool.push(-v);
            }
        }
        // Negative values between -2^52 and -2^51 are spaced by 0.5, so the sweet-number
        // rounding leaves a fraction that the conversion truncates.
        for step in [0u32, 1, 2, 3, 7, 1000] {
            let v = -(2_251_799_813_685_248.0 + f64::from(step) * 0.5);
            pool.push(v);
            pool.push(v - 0.5);
            pool.push(-v);
            pool.push(v / 10.0);
            pool.push(v / 1000.0);
        }
        pool
    }

    #[test]
    fn kernel_scores_edge_values_like_the_scalar_path() {
        let pool = edge_values();
        for len in [1, 7, 8, 9, 15, 16, 17, 24, 64] {
            for seed in 0..40u64 {
                let mut rng = Lcg::from_seed(((len as u64) << 8) | seed);
                // Half the seeds draw from the whole pool, the rest mix it into decimal data.
                let values: Vec<f64> = (0..len)
                    .map(|_| {
                        if seed % 2 == 0 || rng.next_below(3) == 0 {
                            pool[rng.next_below(pool.len())]
                        } else {
                            rng.next_decimal(100.0, 2)
                        }
                    })
                    .collect();
                check_kernel_matches_scalar(&values, &format!("len {len}, seed {seed}"));
            }
        }
        for v in &pool {
            check_kernel_matches_scalar(&[*v; 9], &format!("{v:e} x 9"));
        }
        check_kernel_matches_scalar(&[0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0], "zeros");
        let mut nans_then_one = [f64::NAN; 9];
        nans_then_one[8] = 1.0;
        check_kernel_matches_scalar(&nans_then_one, "eight NaNs then one");
    }

    #[test]
    fn search_returns_the_same_pair_with_and_without_the_kernel() {
        let pool = edge_values();
        for kind in 0..KINDS {
            for len in SEARCH_LENGTHS {
                for seed in 0..10u64 {
                    let mut rng =
                        Lcg::from_seed(((kind as u64) << 40) | ((len as u64) << 8) | seed);
                    let mut values = gen_values(&mut rng, kind, len);
                    if seed % 3 == 0 && !values.is_empty() {
                        for _ in 0..4 {
                            let at = rng.next_below(values.len());
                            values[at] = pool[rng.next_below(pool.len())];
                        }
                    }
                    for hint in [None, Some(Exponents { e: 2, f: 0 })] {
                        assert_eq!(
                            search_exponents_with(&values, hint, kernel(), 0),
                            search_exponents_with(&values, hint, None, 0),
                            "kind {kind}, len {len}, seed {seed}, hint {hint:?}"
                        );
                    }
                }
            }
        }
    }

    fn check_hints_do_not_change_the_search<T: ALPFloat>(values: &[T], context: &str) {
        let expected = T::find_best_exponents(values);
        let mut hints = vec![
            expected,
            Exponents { e: 0, f: 0 },
            Exponents { e: 1, f: 0 },
            Exponents { e: 1, f: 1 },
            Exponents { e: 3, f: 1 },
            Exponents {
                e: T::MAX_EXPONENT - 1,
                f: 0,
            },
            Exponents {
                e: T::MAX_EXPONENT - 1,
                f: T::MAX_EXPONENT - 1,
            },
            // Invalid: `e` out of range, or `f` above `e`.
            Exponents {
                e: T::MAX_EXPONENT,
                f: 0,
            },
            Exponents { e: u8::MAX, f: 0 },
            Exponents { e: 0, f: 1 },
            Exponents { e: 2, f: 3 },
            Exponents {
                e: T::MAX_EXPONENT,
                f: T::MAX_EXPONENT,
            },
        ];
        hints.push(frozen_search(&values[..values.len() / 2]));
        for hint in hints {
            assert_eq!(
                T::find_best_exponents_with_hint(values, hint),
                expected,
                "{context}, hint {hint}"
            );
            assert_eq!(find_best_exponents_with_hint(values, hint), expected);
        }
    }

    #[test]
    fn hint_does_not_change_the_result_on_random_inputs() {
        for kind in 0..KINDS {
            for len in SEARCH_LENGTHS {
                for seed in 0..8u64 {
                    let mut rng =
                        Lcg::from_seed(((kind as u64) << 40) | ((len as u64) << 8) | seed);
                    let values = gen_values(&mut rng, kind, len);
                    let context = format!("kind {kind}, len {len}, seed {seed}");
                    check_hints_do_not_change_the_search(&values, &format!("f64, {context}"));
                    let f32s: Vec<f32> = values.iter().map(|&v| v as f32).collect();
                    check_hints_do_not_change_the_search(&f32s, &format!("f32, {context}"));
                }
            }
        }
    }

    #[test]
    fn hint_does_not_change_the_result_on_exception_only_inputs() {
        for len in [1, 7, 8, 9, 64, 65, 500] {
            for value in [f64::NAN, f64::INFINITY, -0.0, 1e300, 1.0 / 3.0] {
                check_hints_do_not_change_the_search(&vec![value; len], "f64");
                check_hints_do_not_change_the_search(&vec![value as f32; len], "f32");
            }
        }
    }

    #[test]
    fn search_finds_the_smallest_size_on_random_inputs() {
        for kind in 0..KINDS {
            for len in [1, 8, 33, 64] {
                for seed in 0..40u64 {
                    let mut rng =
                        Lcg::from_seed(((kind as u64) << 40) | ((len as u64) << 8) | seed);
                    let values = gen_values(&mut rng, kind, len);
                    let found = f64::find_best_exponents(&values);
                    let exhaustive = reference_search(&values);
                    assert_eq!(
                        f64::estimate_encoded_size_for_exponents(&values, found),
                        f64::estimate_encoded_size_for_exponents(&values, exhaustive),
                        "kind {kind}, len {len}, seed {seed}: {found} against {exhaustive}"
                    );
                }
            }
        }
    }

    #[test]
    fn search_matches_frozen_search_on_exception_only_inputs() {
        for len in [1, 7, 8, 9, 64, 65, 500] {
            for value in [f64::NAN, f64::INFINITY, -0.0, 1e300, 1.0 / 3.0] {
                check_search_matches_frozen(&vec![value; len], &format!("f64 {value} x {len}"));
                check_search_matches_frozen(
                    &vec![value as f32; len],
                    &format!("f32 {value} x {len}"),
                );
            }
        }
    }

    #[test]
    fn interleaved_sample_holds_the_planned_values() {
        for len in [0, 1, 7, 63, 64, 65, 100, 1000, 4097] {
            let values: Vec<f64> = (0..len).map(|i| i as f64).collect();
            let plan = SamplePlan::subsample(len, SAMPLE_SIZE, SAMPLE_BLOCK);
            let (sample, count) = gather_interleaved(&values, &plan);
            let mut gathered = sample[..count].to_vec();
            let mut planned: Vec<f64> = plan.iter(&values).copied().collect();
            gathered.sort_by(f64::total_cmp);
            planned.sort_by(f64::total_cmp);
            assert_eq!(gathered, planned, "len {len}");
            if len > SAMPLE_SIZE {
                // Slot `offset * runs + run` holds offset `offset` of run `run`.
                for (run, range) in plan.ranges().iter().enumerate() {
                    for offset in 0..range.len() {
                        assert_eq!(
                            sample[offset * plan.ranges().len() + run],
                            (range.start + offset) as f64
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_estimate_matches_unbounded_estimate() {
        let mut rng = Lcg::new();
        let sample: Vec<f64> = (0..SAMPLE_SIZE)
            .map(|i| rng.next_decimal(100.0, if i % 4 == 0 { 8 } else { 2 }))
            .collect();
        for e in 0..f64::MAX_EXPONENT {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let size = f64::estimate_encoded_size_for_exponents(&sample, exp);
                assert_eq!(estimate_encoded_size_within(&sample, exp, size), Some(size));
                assert_eq!(
                    estimate_encoded_size_within(&sample, exp, usize::MAX),
                    Some(size)
                );
                let patches = (size - {
                    let (_, encoded, ..) = f64::encode(&sample, Some(exp));
                    f64::estimate_encoded_size(&encoded, &[])
                }) / patch_bytes::<f64>();
                if patches > 0 {
                    assert_eq!(
                        estimate_encoded_size_within(
                            &sample,
                            exp,
                            patches * patch_bytes::<f64>() - 1
                        ),
                        None
                    );
                }
            }
        }
    }

    // A strided sample would see only integers and miss the five-decimal values.
    #[test]
    fn sampling_is_robust_to_periodic_input() {
        let mut rng = Lcg::new();
        for len in [SAMPLE_SIZE * 64, 65_536, 100_003] {
            let period = len / SAMPLE_SIZE;
            let values: Vec<f64> = (0..len)
                .map(|i| {
                    if i % period == 0 {
                        rng.next_decimal(1000.0, 0)
                    } else {
                        rng.next_decimal(1000.0, 5)
                    }
                })
                .collect();

            let exponents = find_best_exponents(&values);
            assert_eq!(exponents.e - exponents.f, 5, "len {len}: {exponents}");
        }
    }

    #[test]
    fn sampled_search_matches_full_scan_on_uniform_data() {
        let mut rng = Lcg::new();
        for digits in [0, 2, 6] {
            let values: Vec<f64> = (0..20_000)
                .map(|_| rng.next_decimal(1000.0, digits))
                .collect();
            let sampled = find_best_exponents(&values);
            let full = reference_search(&values);
            assert_eq!(
                sampled.e - sampled.f,
                full.e - full.f,
                "{digits} digits: sampled {sampled}, full scan {full}"
            );
            // Rounding can still produce exceptions, so compare against the full scan.
            let (_, _, sampled_patches, ..) = encode(&values, Some(sampled));
            let (_, _, full_patches, ..) = encode(&values, Some(full));
            assert!(
                sampled_patches.len() <= full_patches.len(),
                "{digits} digits: {} exceptions sampled, {} with a full scan",
                sampled_patches.len(),
                full_patches.len()
            );
        }
    }

    #[test]
    fn integer_values_use_identity_exponents() {
        let f32s = [0.0_f32, 1.0, 42.0, 65_536.0];
        assert_eq!(find_best_exponents(&f32s), Exponents { e: 0, f: 0 });

        let f64s = [0.0_f64, 1.0, 42.0, 65_536.0];
        assert_eq!(find_best_exponents(&f64s), Exponents { e: 0, f: 0 });
    }

    #[test]
    fn equal_exponents_are_considered() {
        let values = [3.0000000000000004_f64; 8];
        let exponents = find_best_exponents(&values);

        assert_eq!(exponents.e, exponents.f);
        assert_ne!(exponents, Exponents { e: 0, f: 0 });
    }

    #[test]
    fn non_finite_numbers() {
        let original = vec![0.0f32, -0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
        let (_, encoded, patch_idx, _, chunk_offsets) = encode(&original, None);

        assert_eq!(patch_idx, vec![1, 2, 3, 4]);
        assert_eq!(encoded, vec![0, 0, 0, 0, 0]);
        assert_eq!(chunk_offsets, vec![0]);
    }

    #[test]
    fn round_trip() {
        let original = vec![1.234f64; 1025];
        let (exponents, encoded, patch_idx, patch_values, chunk_offsets) = encode(&original, None);

        assert_eq!(exponents.e - exponents.f, 3);
        assert_eq!(encoded, vec![1234i64; 1025]);
        assert!(patch_idx.is_empty());
        assert!(patch_values.is_empty());
        assert_eq!(chunk_offsets, vec![0, 0]);

        assert_eq!(decode::<f64>(&encoded, exponents), original);
    }

    #[test]
    fn decode_matches_decode_single() {
        let original = vec![1.234f32, 5.678, -9.0, 0.001];
        let (exponents, encoded, ..) = encode(&original, None);

        let decoded = decode::<f32>(&encoded, exponents);
        assert_eq!(decoded, original);

        let mut into = vec![0f32; encoded.len()];
        decode_into::<f32>(&encoded, exponents, &mut into);
        assert_eq!(into, original);

        let mut inplace = encoded;
        decode_slice_inplace::<f32>(&mut inplace, exponents);
        // SAFETY: `i32` and `f32` have the same layout, and the slice now holds decoded floats.
        let inplace: &[f32] = unsafe { transmute(inplace.as_slice()) };
        assert_eq!(inplace, original);
    }

    #[test]
    fn patch_compaction_matches_scalar() {
        fn check<F: ALPFloat>() {
            let exp = Exponents { e: 3, f: 0 };
            let clean = F::from(1.234).expect("finite value fits both float types");
            let exceptions = [F::nan(), F::infinity(), F::neg_infinity(), -F::zero()];
            for len in [0, 1, 7, 8, 9, 1023, 1024, 1025, 2049] {
                for stride in [1, 2, 32, len + 1] {
                    let mut values = vec![clean; len];
                    for (index, value) in values.iter_mut().step_by(stride).enumerate() {
                        *value = exceptions[index % exceptions.len()];
                    }
                    // Also exercises an all-exception prefix followed by the first fill value.
                    if stride == 1 {
                        values.push(clean);
                    }
                    let expected: Vec<u64> = values
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| F::encode_single(**value, exp).is_none())
                        .map(|(index, _)| index as u64)
                        .collect();
                    let (_, encoded, positions, patches, _) = encode(&values, Some(exp));
                    assert_eq!(positions, expected);
                    assert_eq!(encoded.len(), values.len());
                    assert_eq!(patches.len(), positions.len());
                    let mut decoded = decode::<F>(&encoded, exp);
                    for (&position, &patch) in positions.iter().zip(&patches) {
                        assert!(patch.is_eq(values[position as usize]));
                        decoded[position as usize] = patch;
                    }
                    assert!(
                        decoded
                            .iter()
                            .zip(&values)
                            .all(|(&actual, &value)| actual.is_eq(value))
                    );
                }
            }
        }
        check::<f64>();
        check::<f32>();
    }

    #[test]
    fn chunk_offsets_are_per_chunk() {
        let mut values = vec![1.0f64; 3 * ENCODE_CHUNK_SIZE];
        values[1023] = std::f64::consts::PI;
        values[1024] = std::f64::consts::E;
        values[1025] = std::f64::consts::PI;

        let (_, _, patch_idx, _, chunk_offsets) = encode(&values, None);
        assert_eq!(patch_idx, vec![1023, 1024, 1025]);
        assert_eq!(chunk_offsets, vec![0, 1, 3]);
    }

    #[test]
    fn chunk_offsets_with_empty_chunks() {
        let mut values = vec![1.0f64; 3 * ENCODE_CHUNK_SIZE];
        values[0] = std::f64::consts::PI;
        values[2048] = std::f64::consts::E;

        let (_, _, patch_idx, _, chunk_offsets) = encode(&values, None);
        assert_eq!(patch_idx, vec![0, 2048]);
        assert_eq!(chunk_offsets, vec![0, 1, 1]);
    }

    #[test]
    fn encode_into_matches_encode() {
        // Also covers the multi-chunk path, where a chunk writes into the middle of the output.
        let mut values = vec![1.234f64; 2 * ENCODE_CHUNK_SIZE + 3];
        values[7] = std::f64::consts::PI;
        values[1500] = std::f64::consts::E;
        values[2050] = f64::NAN;

        let (exponents, encoded, patch_indices, patch_values, chunk_offsets) =
            encode(&values, None);

        let mut into_encoded: Vec<i64> = Vec::with_capacity(values.len());
        let mut into_patch_indices = Vec::new();
        let mut into_patch_values = Vec::new();
        let mut into_chunk_offsets = Vec::new();
        let into_exponents = encode_into(
            &values,
            None,
            &mut into_encoded.spare_capacity_mut()[..values.len()],
            &mut into_patch_indices,
            &mut into_patch_values,
            &mut into_chunk_offsets,
        );
        // SAFETY: `encode_into` initializes every element of the output.
        unsafe { into_encoded.set_len(values.len()) };

        assert_eq!(into_exponents, exponents);
        assert_eq!(into_encoded, encoded);
        assert_eq!(into_patch_indices, patch_indices);
        assert!(
            into_patch_values
                .iter()
                .zip(&patch_values)
                .all(|(a, b)| a.is_eq(*b))
        );
        assert_eq!(into_chunk_offsets, chunk_offsets);
    }

    #[test]
    #[should_panic(expected = "output buffer must hold exactly one element per value")]
    fn encode_into_rejects_wrong_sized_output() {
        let values = vec![1.234f64; 4];
        let mut encoded: Vec<i64> = Vec::with_capacity(2);
        encode_into(
            &values,
            None,
            &mut encoded.spare_capacity_mut()[..2],
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
    }

    #[test]
    fn encode_single_round_trips() {
        let exponents = Exponents { e: 16, f: 13 };
        assert_eq!(encode_single(1.234f64, exponents), Some(1234));
        assert_eq!(encode_single(std::f64::consts::PI, exponents), None);
        assert_eq!(decode_single::<f64>(1234, exponents), 1.234);
    }
}
