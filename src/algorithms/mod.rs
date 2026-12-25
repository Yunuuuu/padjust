mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
mod holm_sidak;
mod hommel;
mod none;
mod qvalue;
mod sidak;
mod two_stage;

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
pub(crate) use holm_sidak::holm_sidak;
pub(crate) use hommel::hommel;
pub(crate) use none::{none, none_iter};
pub use qvalue::Pi0;
pub(crate) use qvalue::qvalue;
pub(crate) use sidak::{sidak, sidak_iter};
pub(crate) use two_stage::{two_stage_bh, two_stage_bky};

use alloc::vec::Vec;

use crate::two_float::TwoFloat;
use crate::{Error, Float};

fn apply_elementwise<T: Float>(
    p: &mut [T],
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [T], usize, usize),
) -> Result<(), Error> {
    let non_nan_len = validate_slice(p)?;
    let n = resolve_n(explicit_n, non_nan_len)?;
    if n > 1 && non_nan_len > 0 {
        f(p, n, non_nan_len);
    }
    Ok(())
}

fn apply_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots = collect_iter(iter)?;
    let non_nan_len = slots.len();
    let n = resolve_n(explicit_n, non_nan_len)?;
    if n > 1 && non_nan_len > 0 {
        f(&mut slots, n);
    }
    Ok(())
}

fn apply_sorted_iter<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    f: impl FnOnce(&mut [&mut T], usize),
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots = collect_iter(iter)?;
    let n = resolve_n(explicit_n, slots.len())?;
    if !slots.is_empty() {
        sort_slots(&mut slots);
        f(&mut slots, n);
    }
    Ok(())
}

/// Outlined from `apply_sorted_iter` so `sort_unstable_by_key` is monomorphized
/// only per float type `T` (`f32`/`f64`) instead of per `(T, I, F)`.
fn sort_slots<T: Float>(slots: &mut [&mut T]) {
    // Validated inputs lie in [0.0, 1.0], so `abs().to_bits()` preserves
    // numeric order (normalizing -0.0 to +0.0); ties always produce
    // identical adjusted p-values, making unstable sort exact.
    slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
}

fn resolve_n(explicit_n: Option<usize>, non_nan_len: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < non_nan_len => Err(Error::InvalidCount {
            n,
            min_n: non_nan_len,
        }),
        Some(n) => Ok(n),
        None => Ok(non_nan_len),
    }
}

fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
    // Fixed chunk size keeps the inner loop branchless (no early return) so
    // LLVM can auto-vectorize validation and non-NaN counting.
    const CHUNK: usize = 64;

    let mut non_nan_len = 0_usize;
    let chunks = p.chunks_exact(CHUNK);
    let remainder = chunks.remainder();

    for (chunk_idx, chunk) in chunks.enumerate() {
        let mut chunk_non_nan = 0_usize;
        let mut has_invalid = false;
        for &value in chunk {
            // Ordered comparisons return false for NaN, so `< 0.0` or `> 1.0`
            // flags exactly non-NaN out-of-range values (including ±inf).
            has_invalid |= value < T::ZERO;
            has_invalid |= value > T::ONE;
            chunk_non_nan += usize::from(!value.is_nan());
        }
        if has_invalid {
            // Cold path: rescan the failing chunk to report the first bad index.
            let base = chunk_idx * CHUNK;
            for (offset, &value) in chunk.iter().enumerate() {
                if value < T::ZERO || value > T::ONE {
                    return Err(Error::InvalidPValue {
                        index: base + offset,
                        value: value.into(),
                    });
                }
            }
            unreachable!();
        }
        non_nan_len += chunk_non_nan;
    }

    let base = p.len() - remainder.len();
    for (offset, &value) in remainder.iter().enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index: base + offset,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut non_nan_len = 0_usize;
    for (index, value) in iter.enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn collect_iter<'a, T, I>(mut iter: I) -> Result<Vec<&'a mut T>, Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let mut slots: Vec<&'a mut T> = Vec::new();
    // A size hint can exceed Vec's limit even when validation stops at the first item.
    let _ = slots.try_reserve_exact(iter.size_hint().0);
    let cap = slots.capacity();
    let mut index = 0_usize;

    // Fast path: write directly into pre-allocated capacity without per-element
    // growth checks (handles slices, Vecs, arrays, and ExactSizeIterators).
    let mut len = 0_usize;
    let ptr = slots.as_mut_ptr();
    while len < cap {
        let Some(slot) = iter.next() else {
            // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
            unsafe { slots.set_len(len) };
            // Return immediately instead of breaking into the fallback loop so
            // non-fused iterators are never polled again after yielding `None`.
            return Ok(slots);
        };
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            // SAFETY: `len < cap <= slots.capacity()`, so `ptr.add(len)` is
            // in-bounds and properly aligned for `&mut T`. `&mut T` has no drop
            // glue, so returning early on error or panic before `set_len`
            // cannot leak resources.
            unsafe { ptr.add(len).write(slot) };
            len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
    unsafe { slots.set_len(len) };

    // Grow on demand if the hint was too small or the reservation failed.
    for slot in iter {
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            slots.push(slot);
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    Ok(slots)
}

// Branchless min/max/clamp helpers for inputs already guaranteed non-`NaN`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn clamp_one(x: f64) -> f64 {
    if x < 1.0 { x } else { 1.0 }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn min_non_nan(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "single-instruction hot-loop scalar helper internal to algorithms"
)]
fn max_non_nan(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Returns a value slightly above `x` (`4 * EPSILON` relative, plus 2 subnormal
/// steps) so a cheap product filter against `upper_bound(x)` never falsely skips
/// a value `<= x` due to floating-point rounding.
#[inline]
fn upper_bound(x: f64) -> f64 {
    x * (1.0 + 4.0 * f64::EPSILON) + f64::from_bits(2)
}

/// `scale_p` scales `p` up to normalize even the smallest subnormal,
/// leaving one full `f64` significand for the correction plus 15 spare bits.
const SUBNORMAL_LIFT: f64 = {
    let normalize_bits = f64::MANTISSA_DIGITS - 1;
    let correction_bits = f64::MANTISSA_DIGITS;
    2_u128.pow(normalize_bits + correction_bits + 15) as f64
};

/// Rounds `lifted / SUBNORMAL_LIFT` once to the nearest even `f64` for
/// non-negative `lifted` whose unlifted value lies at or below `f64::MIN_POSITIVE`.
#[cold]
fn round_scaled_subnormal(lifted: TwoFloat) -> f64 {
    const HALF_SUBNORMAL_ULP_LIFTED: f64 = f64::from_bits(1) * SUBNORMAL_LIFT * 0.5;

    if lifted.hi() < f64::MIN_POSITIVE {
        return 0.0;
    }
    let s = lifted.hi() / SUBNORMAL_LIFT;
    let err = lifted - s * SUBNORMAL_LIFT;
    let bits = s.to_bits();
    let is_odd = (bits & 1) != 0;
    if err > HALF_SUBNORMAL_ULP_LIFTED || (err == HALF_SUBNORMAL_ULP_LIFTED && is_odd) {
        f64::from_bits(bits + 1)
    } else if err < -HALF_SUBNORMAL_ULP_LIFTED || (err == -HALF_SUBNORMAL_ULP_LIFTED && is_odd) {
        f64::from_bits(bits - 1)
    } else {
        s
    }
}

/// Evaluates `(p * numerator) / denominator` for non-negative `p` and positive
/// `TwoFloat` `numerator` and `denominator`.
#[inline]
fn scale_p(p: f64, numerator: TwoFloat, denominator: TwoFloat) -> f64 {
    if p == 0.0 {
        return p;
    }

    if denominator == 1.0 && numerator.lo() == 0.0 {
        return p * numerator.hi();
    }

    let product = TwoFloat::new_mul(p, numerator.hi());
    let quotient = product.hi() / denominator.hi();
    if quotient >= f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        // Multiply back to find how much of p * numerator the quotient missed.
        // Include the low parts in the remainder so we only correct the quotient once.
        let back = TwoFloat::new_mul(quotient, denominator.hi());
        let low = product.lo() + p * numerator.lo() - quotient * denominator.lo();
        let remainder = (product.hi() - back.hi()) - back.lo() + low;
        return quotient + remainder / denominator.hi();
    }

    // The correction can underflow even when the quotient is normal.
    let lifted = ((p * SUBNORMAL_LIFT) * numerator) / denominator;
    if lifted.hi() >= f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        return lifted.hi() / SUBNORMAL_LIFT;
    }
    round_scaled_subnormal(lifted)
}

/// Evaluates `1 - (1 - p)^exp` for `p` in `[0.0, 1.0]` and integer `exp >= 1`.
///
/// Uses double-double binary exponentiation on `s_m = 1 - (1 - p)^m` via
/// `s_{2m} = s_m * (2 - s_m)` and `s_{m+1} = s_m + p * (1 - s_m)`, avoiding
/// cancellation near `p = 0` and avoiding `ln_1p`/`exp_m1` double rounding.
#[inline]
fn sidak_scale(p: f64, exp: usize) -> f64 {
    // Since `(1 - p)^exp <= e^(-p * exp)` and `e^(-37.5) < 2^-54 = 0.5 * ulp(1.0-)`,
    // any input with `p * exp > 37.5` rounds to `1.0` in `f64`.
    const SATURATE: f64 = 37.5;

    if p == 0.0 || exp <= 1 {
        return p;
    }
    if p >= 1.0 || p * (exp as f64) > SATURATE {
        return 1.0;
    }

    let mut bit = 1_usize << (usize::BITS - 2 - exp.leading_zeros());
    let base = TwoFloat::from(p);
    let mut s = base;
    while bit > 0 {
        s *= 2.0 - s;
        if (exp & bit) != 0 {
            s += base * (1.0 - s);
        }
        bit >>= 1;
    }
    s.hi()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn validate_slice_counts_non_nan_across_chunk_boundaries() {
        let mut buf = vec![0.25_f64; 140];
        buf[0] = f64::NAN;
        buf[63] = f64::NAN;
        buf[64] = -0.0;
        buf[139] = f64::NAN;

        assert_eq!(validate_slice(&buf), Ok(137));
    }

    #[test]
    fn validate_slice_reports_first_invalid_index_across_chunk_boundaries() {
        for bad_idx in [0_usize, 63, 64, 65, 130] {
            let mut buf = vec![0.01_f64; 140];
            buf[10] = f64::NAN;
            buf[bad_idx] = 1.5;

            assert_eq!(
                validate_slice(&buf),
                Err(Error::InvalidPValue {
                    index: bad_idx,
                    value: 1.5,
                })
            );
        }
    }

    #[test]
    fn resolve_n_defaults_to_non_nan_count_and_rejects_smaller_n() {
        assert_eq!(resolve_n(None, 4), Ok(4));
        assert_eq!(resolve_n(Some(4), 4), Ok(4));
        assert_eq!(resolve_n(Some(10), 4), Ok(10));
        assert_eq!(resolve_n(Some(0), 0), Ok(0));
        assert_eq!(
            resolve_n(Some(2), 3),
            Err(Error::InvalidCount { n: 2, min_n: 3 })
        );
    }

    #[test]
    fn collect_iter_handles_oversized_size_hint_without_panicking() {
        let mut bad = 2.0_f64;
        let tail = (1..usize::MAX).map(|_| unreachable!("stop at the invalid value"));
        let iter = core::iter::once(&mut bad).chain(tail);
        assert_eq!(iter.size_hint().0, usize::MAX);

        assert_eq!(
            collect_iter(iter),
            Err(Error::InvalidPValue {
                index: 0,
                value: 2.0,
            })
        );
    }

    #[test]
    fn collect_iter_stops_at_first_none_for_non_fused_iterators() {
        struct NonFused<'a> {
            step: usize,
            rest: &'a mut [f64],
        }

        impl<'a> Iterator for NonFused<'a> {
            type Item = &'a mut f64;

            fn next(&mut self) -> Option<Self::Item> {
                let step = self.step;
                self.step += 1;
                if step == 2 {
                    return None;
                }
                let slice = core::mem::take(&mut self.rest);
                let (head, tail) = slice.split_first_mut()?;
                self.rest = tail;
                Some(head)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.rest.len(), None)
            }
        }

        let mut data = [f64::NAN, 0.01, 0.1];
        let slots = collect_iter(NonFused {
            step: 0,
            rest: &mut data,
        })
        .expect("valid prefix before None");

        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].to_bits(), 0.01_f64.to_bits());
        assert_eq!(data[2].to_bits(), 0.1_f64.to_bits());
    }

    #[test]
    fn collect_iter_grows_when_size_hint_is_zero() {
        let mut items = [
            (true, 0.01_f64),
            (false, 2.5),
            (true, f64::NAN),
            (true, 0.04),
        ];
        let filtered = items.iter_mut().filter(|(keep, _)| *keep).map(|(_, p)| p);
        assert_eq!(filtered.size_hint().0, 0);

        let slots = collect_iter(filtered).expect("valid filtered items");
        let collected: Vec<f64> = slots.iter().map(|s| **s).collect();
        assert_eq!(collected, [0.01, 0.04]);
    }

    #[test]
    fn sort_slots_orders_ascending_and_normalizes_negative_zero() {
        let mut values = [0.2_f64, -0.0, 0.0, 0.01, 1.0];
        let mut slots: Vec<&mut f64> = values.iter_mut().collect();
        sort_slots(&mut slots);

        let ordered: Vec<f64> = slots.iter().map(|s| **s).collect();
        assert_eq!(ordered[0].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(ordered[1].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ordered[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.01_f64, 0.2, 1.0].map(f64::to_bits)
        );
    }

    #[test]
    fn scale_p_rounds_half_ulp_midpoint_to_even() {
        // Exact `(0.9771689497716894_f64 * 219) / 214 == 1 - 2^-54` (midpoint),
        // which rounds to even at 1.0; multiplying by `1.0 / 214.0` drifts down 1 ULP.
        let got = scale_p(0.977_168_949_771_689_4, 219.0.into(), 214.0.into());
        assert_eq!(got.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn scale_p_rounds_a_single_product_once() {
        let p = 0.671_271_767_593_803_5_f64;
        let factor = 0.889_503_191_048_999_1;
        assert_eq!(
            scale_p(p, factor.into(), 1.0.into()).to_bits(),
            (p * factor).to_bits()
        );
    }

    #[test]
    fn scale_p_keeps_the_correction_near_min_positive() {
        // In units of the smallest subnormal, (2^52 + 2) * 5 / 3 is an integer.
        let bits = f64::MIN_POSITIVE.to_bits() + 2;
        let got = scale_p(f64::from_bits(bits), 5.0.into(), 3.0.into());
        assert_eq!(got.to_bits(), bits * 5 / 3);
    }

    #[test]
    fn scale_p_rounds_subnormal_midpoints() {
        let unit = f64::from_bits(1);
        let tiny = f64::EPSILON / 16.0;
        let scaled_bits = |midpoint, correction| {
            let numerator = TwoFloat::new_add(midpoint, correction);
            scale_p(unit, numerator, 1.0.into()).to_bits()
        };

        // In units of the smallest subnormal, 2.5 rounds to the even value 2.
        assert_eq!(scaled_bits(2.5, tiny), 3);
        assert_eq!(scaled_bits(2.5, -tiny), 2);
        assert_eq!(scaled_bits(2.5, 0.0), 2);

        let first_normal = f64::MIN_POSITIVE.to_bits();
        let midpoint = f64::MIN_POSITIVE / unit - 0.5;
        assert_eq!(scaled_bits(midpoint, -tiny), first_normal - 1);
        assert_eq!(scaled_bits(midpoint, tiny), first_normal);
    }
}
