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

use crate::fma::fma;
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
    // Keep as separate multiply + add rather than FMA: `f64::from_bits(2)` is
    // subnormal, which triggers a ~100-cycle microcode assist in x86 `vfmadd`.
    x * (1.0 + 4.0 * f64::EPSILON) + f64::from_bits(2)
}

/// Above this limit, adjacent counts can round to the same `f64`.
#[inline]
fn is_large_usize(n: usize) -> bool {
    n as u128 > 1 << f64::MANTISSA_DIGITS
}

/// Converts a `usize` count into `f64`.
///
/// When `LARGE` is false, callers guarantee `count <= 2^53` (well within
/// `i64::MAX`), so converting via `i64` uses a single signed `cvtsi2sd`
/// instruction on baseline x86-64 SSE2 instead of the multi-instruction
/// unsigned `u64 -> f64` sequence.
#[inline]
fn usize_to_f64<const LARGE: bool>(count: usize) -> f64 {
    if LARGE {
        count as f64
    } else {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "callers pass counts at most 2^53, which fit non-negatively in i64"
        )]
        {
            count as i64 as f64
        }
    }
}

/// Converts a `usize` count into `TwoFloat`, avoiding the `usize -> TwoFloat`
/// split check when `LARGE` is false (callers guarantee `count <= 2^53`).
#[inline]
fn usize_to_two_float<const LARGE: bool>(count: usize) -> TwoFloat {
    if LARGE {
        TwoFloat::from(count)
    } else {
        TwoFloat::from(usize_to_f64::<false>(count))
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
/// Uses a fast error-bounded check (Ziv's strategy) and falls back to
/// `round_scaled_midpoint` only when the result lands within `16 * EPSILON^2`
/// of an `f64` rounding midpoint.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-loop scaling helper; inlining lets TwoStageBKY CSE p * count and eliminates XMM spills"
)]
fn fused_scale(x: f64, numerator: TwoFloat, denominator: TwoFloat) -> f64 {
    if x == 0.0 {
        return x;
    }

    if denominator == 1.0 && numerator.lo() == 0.0 {
        return x * numerator.hi();
    }

    let prod_hi = x * numerator.hi();
    let quotient = prod_hi / denominator.hi();
    if quotient >= f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        // Defer `new_mul_with_fma` until after the normal-range guard so tiny or
        // subnormal inputs heading to `fused_scale_tiny` never execute a wasted
        // subnormal FMA.
        let product = TwoFloat::new_mul_with_fma(x, numerator.hi());
        // Multiply back to find how much of x * numerator the quotient missed.
        // Include the low parts in the remainder so we only correct the quotient once.
        let remainder = fma(-quotient, denominator.hi(), product.hi())
            .and_then(|high_rem| {
                let mid = fma(x, numerator.lo(), product.lo())?;
                let low = fma(-quotient, denominator.lo(), mid)?;
                Some(high_rem + low)
            })
            .unwrap_or_else(|| {
                let back = TwoFloat::new_mul(quotient, denominator.hi());
                let low = product.lo() + x * numerator.lo() - quotient * denominator.lo();
                (product.hi() - back.hi()) - back.lo() + low
            });
        let corr = remainder / denominator.hi();
        let margin = quotient * (16.0 * f64::EPSILON * f64::EPSILON);
        let lo = quotient + (corr - margin);
        let hi = quotient + (corr + margin);
        #[expect(
            clippy::float_cmp,
            reason = "Ziv's test checks whether both interval endpoints round to the same f64"
        )]
        if lo == hi {
            return lo;
        }
        return round_scaled_midpoint(x, numerator, denominator, product, lo);
    }

    fused_scale_tiny(x, numerator, denominator)
}

/// Evaluates `(x * numerator) / denominator` when `quotient` is small enough
/// that the `TwoFloat` correction can underflow, lifting `x` by `SUBNORMAL_LIFT`.
#[cold]
fn fused_scale_tiny(x: f64, numerator: TwoFloat, denominator: TwoFloat) -> f64 {
    let x_lifted = x * SUBNORMAL_LIFT;
    let lifted = (x_lifted * numerator) / denominator;
    if lifted.hi() > f64::MIN_POSITIVE * SUBNORMAL_LIFT {
        let margin = lifted.hi() * (16.0 * f64::EPSILON * f64::EPSILON);
        let lo = lifted.hi() + (lifted.lo() - margin);
        let hi = lifted.hi() + (lifted.lo() + margin);
        #[expect(
            clippy::float_cmp,
            reason = "Ziv's test checks whether both interval endpoints round to the same f64"
        )]
        let adjusted = if lo == hi {
            lo
        } else {
            round_scaled_midpoint(
                x_lifted,
                numerator,
                denominator,
                TwoFloat::new_mul_with_fma(x_lifted, numerator.hi()),
                lo,
            )
        };
        return adjusted / SUBNORMAL_LIFT;
    }
    round_scaled_subnormal(x_lifted, numerator, denominator, lifted)
}

/// Rounds `(x_lifted * numerator) / (denominator * SUBNORMAL_LIFT)` once to
/// the nearest even `f64` when the unlifted value lies at or below
/// `f64::MIN_POSITIVE`, using the division-free exact residual.
#[cold]
fn round_scaled_subnormal(
    x_lifted: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    lifted: TwoFloat,
) -> f64 {
    const HALF_SUBNORMAL_ULP_LIFTED: f64 = f64::from_bits(1) * SUBNORMAL_LIFT * 0.5;

    if lifted.hi() < f64::MIN_POSITIVE {
        return 0.0;
    }
    let s = lifted.hi() / SUBNORMAL_LIFT;
    let s_lifted = s * SUBNORMAL_LIFT;
    let bits = s.to_bits();

    let product = TwoFloat::new_mul_with_fma(x_lifted, numerator.hi());
    let back = TwoFloat::new_mul_with_fma(s_lifted, denominator.hi());
    let high =
        TwoFloat::new_sub(product.hi(), back.hi()) + TwoFloat::new_sub(product.lo(), back.lo());
    let s_den_lo = TwoFloat::new_mul_with_fma(s_lifted, denominator.lo());
    let error = high + TwoFloat::new_mul_with_fma(x_lifted, numerator.lo()) - s_den_lo;

    let (neighbor_bits, distance) = if error < 0.0 {
        (bits.saturating_sub(1), -error)
    } else {
        (bits + 1, error)
    };
    let half = denominator * HALF_SUBNORMAL_ULP_LIFTED;
    // When `denominator.lo() * HALF_SUBNORMAL_ULP_LIFTED` underflows to 0.0:
    // - If `s_den_lo` also underflowed (or `s == 0`), the net omitted term in
    //   `(s_lifted ± H) * denominator.lo()` has the sign of `denominator.lo()`,
    //   so the tie breaks toward `neighbor` iff `(error < 0.0) == (denominator.lo() > 0.0)`.
    // - If `s_den_lo` was nonzero (already included in `error`), only `half`
    //   missed `denominator.lo() * H`, so `distance > true_half` iff `denominator.lo() < 0.0`.
    let break_tie =
        if denominator.lo() != 0.0 && denominator.lo() * HALF_SUBNORMAL_ULP_LIFTED == 0.0 {
            // Without hardware FMA, Veltkamp splitting on an underflowing subnormal
            // product can yield `hi = ±u, lo = ∓u` whose net sum is still zero.
            if s_den_lo.hi() + s_den_lo.lo() == 0.0 {
                (error < 0.0) == (denominator.lo() > 0.0)
            } else {
                denominator.lo() < 0.0
            }
        } else {
            (bits & 1) != 0
        };
    if distance > half || (distance == half && break_tie) {
        f64::from_bits(neighbor_bits)
    } else {
        s
    }
}

/// When `fused_scale` lands near an `f64` rounding midpoint, compare the
/// exact residual `x * numerator - adjusted * denominator` against half a step
/// before dividing by `denominator`, keeping both parts of each product.
#[cold]
fn round_scaled_midpoint(
    x: f64,
    numerator: TwoFloat,
    denominator: TwoFloat,
    product: TwoFloat,
    adjusted: f64,
) -> f64 {
    let back = TwoFloat::new_mul_with_fma(adjusted, denominator.hi());
    // `product.hi()` and `back.hi()` are nearly equal, so their difference is
    // exact; keep the residual of `product.lo() - back.lo()` via `new_sub`.
    let high = (product.hi() - back.hi()) + TwoFloat::new_sub(product.lo(), back.lo());
    let denominator_correction = TwoFloat::new_mul_with_fma(adjusted, denominator.lo());
    let error = high + TwoFloat::new_mul_with_fma(x, numerator.lo()) - denominator_correction;
    let (neighbor, distance) = if error < 0.0 {
        (f64::from_bits(adjusted.to_bits() - 1), -error)
    } else {
        (f64::from_bits(adjusted.to_bits() + 1), error)
    };
    let half = denominator * (0.5 * (neighbor - adjusted).abs());
    if distance == half
        && denominator.lo() != 0.0
        && denominator_correction.hi() + denominator_correction.lo() == 0.0
    {
        // The missing correction makes the quotient larger for a smaller denominator.
        return if denominator.lo() < 0.0 {
            max_non_nan(adjusted, neighbor)
        } else {
            min_non_nan(adjusted, neighbor)
        };
    }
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
        fused_scale(x, count.into(), TwoFloat::ONE)
    } else {
        x * usize_to_f64::<false>(count)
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

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_count_refines_tiny_values_in_lifted_branch() {
        let n = (1_usize << (f64::MANTISSA_DIGITS + 2)) + 3;
        let p = 3.420_447_334_415_313_4e-290_f64;
        let expected = 1.232_346_027_257_057e-273_f64.to_bits();

        let mut single = [p];
        bonferroni(&mut single, Some(n)).unwrap();
        assert_eq!(single[0].to_bits(), expected);

        let mut values = [[p]; 5];
        for (adjust, value) in [holm, hochberg, hommel, benjamini_hochberg, two_stage_bh]
            .into_iter()
            .zip(&mut values)
        {
            adjust(value.iter_mut(), Some(n)).unwrap();
        }
        assert_eq!(values.map(|value| value[0].to_bits()), [expected; 5]);
    }

    #[test]
    fn fused_scale_rounds_half_ulp_midpoint_to_even() {
        // Exact `(0.9771689497716894_f64 * 219) / 214 == 1 - 2^-54` (midpoint),
        // which rounds to even at 1.0; multiplying by `1.0 / 214.0` drifts down 1 ULP.
        let got = fused_scale(0.977_168_949_771_689_4, 219.0.into(), 214.0.into());
        assert_eq!(got.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn fused_scale_keeps_the_sign_of_an_underflowed_denominator_correction() {
        // Both products divided by 2 land exactly between adjacent f64 values.
        let correction = f64::from_bits(2);
        let above = fused_scale(0.02, 3.0.into(), TwoFloat::new_sub(2.0, correction));
        let below = fused_scale(0.05, 3.0.into(), TwoFloat::new_add(2.0, correction));
        assert_eq!(above.to_bits(), 0.03_f64.to_bits() + 1);
        assert_eq!(below.to_bits(), 0.075_f64.to_bits());
    }

    #[test]
    fn fused_scale_keeps_the_denominator_correction_after_lifting() {
        // For the largest subnormal p, 3*p is a midpoint and 3*p/(1 - 3*p) lies just above it.
        let p = f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1);
        let got = fused_scale(p, 3.0.into(), TwoFloat::new_sub(1.0, 3.0 * p));
        assert_eq!(got.to_bits(), (3.0 * p).to_bits() + 1);
    }

    #[test]
    fn fused_scale_rounds_a_single_product_once() {
        let p = 0.671_271_767_593_803_5_f64;
        let factor = 0.889_503_191_048_999_1;
        assert_eq!(
            fused_scale(p, factor.into(), 1.0.into()).to_bits(),
            (p * factor).to_bits()
        );
    }

    #[test]
    fn fused_scale_keeps_the_correction_near_min_positive() {
        // In units of the smallest subnormal, (2^52 + 2) * 5 / 3 is an integer.
        let bits = f64::MIN_POSITIVE.to_bits() + 2;
        let got = fused_scale(f64::from_bits(bits), 5.0.into(), 3.0.into());
        assert_eq!(got.to_bits(), bits * 5 / 3);
    }

    #[test]
    fn fused_scale_rounds_subnormal_midpoints() {
        let unit = f64::from_bits(1);
        let tiny = f64::EPSILON / 16.0;
        let scaled_bits = |midpoint, correction| {
            let numerator = TwoFloat::new_add(midpoint, correction);
            fused_scale(unit, numerator, 1.0.into()).to_bits()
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
