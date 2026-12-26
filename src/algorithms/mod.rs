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

use crate::two_float::TwoFloat;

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

/// Above this limit, adjacent counts can round to the same `f64`.
#[inline]
fn is_large_usize(n: usize) -> bool {
    n as u128 > 1 << f64::MANTISSA_DIGITS
}

#[inline]
fn is_large_two_float(scale: TwoFloat) -> bool {
    scale.hi() >= (1_u64 << f64::MANTISSA_DIGITS) as f64 && scale.lo() != 0.0
}

/// Converts a `usize` count into `TwoFloat`, avoiding the `usize -> TwoFloat`
/// split check when `LARGE` is false (callers guarantee `count <= 2^53`).
#[inline]
fn usize_to_two_float<const LARGE: bool>(count: usize) -> TwoFloat {
    if LARGE {
        TwoFloat::from(count)
    } else {
        TwoFloat::from(count as f64)
    }
}

/// `fused_scale` scales `x` up to normalize even the smallest subnormal,
/// leaving one full `f64` significand for the correction plus 15 spare bits.
const SUBNORMAL_LIFT: f64 = {
    let normalize_bits = f64::MANTISSA_DIGITS - 1;
    let correction_bits = f64::MANTISSA_DIGITS;
    2_u128.pow(normalize_bits + correction_bits + 15) as f64
};

/// Evaluates `(x * numerator) / denominator` for non-negative finite `x` and
/// positive `TwoFloat` `numerator` and `denominator` without overflow.
///
/// When `LARGE` is true, refines midpoint rounding if `numerator.lo() != 0.0`
/// so rounding `x * numerator.lo()` cannot flip which side of a midpoint the
/// result lies on.
#[inline]
fn fused_scale<const LARGE: bool>(x: f64, numerator: TwoFloat, denominator: TwoFloat) -> f64 {
    if x == 0.0 {
        return x;
    }

    if denominator == 1.0 && numerator.lo() == 0.0 {
        return x * numerator.hi();
    }

    let product = TwoFloat::new_mul(x, numerator.hi());
    let quotient = product.hi() / denominator.hi();
    if quotient >= f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        // Multiply back to find how much of x * numerator the quotient missed.
        // Include the low parts in the remainder so we only correct the quotient once.
        let back = TwoFloat::new_mul(quotient, denominator.hi());
        let low = product.lo() + x * numerator.lo() - quotient * denominator.lo();
        let remainder = (product.hi() - back.hi()) - back.lo() + low;
        let adjusted = quotient + remainder / denominator.hi();
        if LARGE && numerator.lo() != 0.0 {
            return round_scaled_large(x, numerator, denominator, product, adjusted);
        }
        return adjusted;
    }

    // The correction can underflow even when the quotient is normal.
    let lifted = ((x * SUBNORMAL_LIFT) * numerator) / denominator;
    if lifted.hi() >= f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        return lifted.hi() / SUBNORMAL_LIFT;
    }
    round_scaled_subnormal(lifted)
}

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

/// For large counts, rounding `x * numerator.lo()` can hide which side of a
/// midpoint the result lies on. Compare the remaining error with half a step
/// before dividing by `denominator`, keeping both parts of each product.
#[cold]
fn round_scaled_large(
    x: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    product: TwoFloat,
    adjusted: f64,
) -> f64 {
    let high = product - TwoFloat::new_mul(adjusted, denominator.hi());
    let error =
        high + TwoFloat::new_mul(x, numerator.lo()) - TwoFloat::new_mul(adjusted, denominator.lo());
    let (neighbor, distance) = if error < 0.0 {
        (f64::from_bits(adjusted.to_bits() - 1), -error)
    } else {
        (f64::from_bits(adjusted.to_bits() + 1), error)
    };
    let half = denominator * (0.5 * (neighbor - adjusted).abs());
    if distance > half || (distance == half && adjusted.to_bits() & 1 != 0) {
        neighbor
    } else {
        adjusted
    }
}

/// Multiply non-negative finite `x` by an integer count, keeping bits lost in a
/// single `f64` when `LARGE` is true. When `LARGE` is false, callers guarantee
/// `count <= 2^53` (which also fits non-negatively in `i64`), avoiding unsigned
/// `u64 -> f64` conversion overhead.
#[inline]
fn fused_mul_usize<const LARGE: bool>(x: f64, count: usize) -> f64 {
    if LARGE {
        fused_scale::<true>(x, count.into(), TwoFloat::ONE)
    } else {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "callers pass counts at most 2^53, which fit non-negatively in i64"
        )]
        let factor = count as i64 as f64;
        x * factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn adjustments_keep_the_low_bit_of_large_counts() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        // p * 2^53 is exactly the f64 for 0.05. The extra comparison rounds it up one step.
        let p = 0.05_f64 * (f64::EPSILON / 2.0);
        let expected = 0.05_f64.to_bits() + 1;
        let mut single = [p];
        bonferroni(&mut single, Some(n)).unwrap();
        assert_eq!(single[0].to_bits(), expected);

        let mut ranked = [0.0, 2.0 * p];
        benjamini_hochberg(ranked.iter_mut(), Some(n)).unwrap();
        assert_eq!(ranked[1].to_bits(), expected);

        // The zero leaves n comparisons for the second p-value.
        let mut values = [[0.0, p]; 3];
        for (adjust, pair) in [holm, hochberg, hommel].into_iter().zip(&mut values) {
            adjust(pair.iter_mut(), Some(n + 1)).unwrap();
        }
        assert_eq!(values.map(|pair| pair[1].to_bits()), [expected; 3]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_count_product_distinguishes_both_sides_of_a_midpoint() {
        let count = (1_usize << (f64::MANTISSA_DIGITS + 2)) + 3;
        let third = 1.0_f64 / 3.0;
        // Multiplying either input by 3 in f64 would lose the deciding bit.
        let lower = third * (f64::EPSILON / 8.0);
        let upper = f64::from_bits(lower.to_bits() + 1);
        assert_eq!(
            fused_mul_usize::<true>(lower, count).to_bits(),
            third.to_bits()
        );
        assert_eq!(
            fused_mul_usize::<true>(upper, count).to_bits(),
            third.to_bits() + 2
        );
    }

    #[test]
    fn fused_scale_rounds_half_ulp_midpoint_to_even() {
        // Exact `(0.9771689497716894_f64 * 219) / 214 == 1 - 2^-54` (midpoint),
        // which rounds to even at 1.0; multiplying by `1.0 / 214.0` drifts down 1 ULP.
        let got = fused_scale::<false>(0.977_168_949_771_689_4, 219.0.into(), 214.0.into());
        assert_eq!(got.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn fused_scale_rounds_a_single_product_once() {
        let p = 0.671_271_767_593_803_5_f64;
        let factor = 0.889_503_191_048_999_1;
        assert_eq!(
            fused_scale::<false>(p, factor.into(), 1.0.into()).to_bits(),
            (p * factor).to_bits()
        );
    }

    #[test]
    fn fused_scale_keeps_the_correction_near_min_positive() {
        // In units of the smallest subnormal, (2^52 + 2) * 5 / 3 is an integer.
        let bits = f64::MIN_POSITIVE.to_bits() + 2;
        let got = fused_scale::<false>(f64::from_bits(bits), 5.0.into(), 3.0.into());
        assert_eq!(got.to_bits(), bits * 5 / 3);
    }

    #[test]
    fn fused_scale_rounds_subnormal_midpoints() {
        let unit = f64::from_bits(1);
        let tiny = f64::EPSILON / 16.0;
        let scaled_bits = |midpoint, correction| {
            let numerator = TwoFloat::new_add(midpoint, correction);
            fused_scale::<false>(unit, numerator, 1.0.into()).to_bits()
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
