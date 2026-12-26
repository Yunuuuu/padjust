use crate::two_float::TwoFloat;
use crate::{Error, Float};

use super::{apply_unsorted_iter, apply_unsorted_slice};

// Since `(1 - p)^exp <= e^(-p * exp)` and `e^(-37.5) < 2^-54 = 0.5 * ulp(1.0-)`,
// any input with `p * exp > 37.5` rounds to `1.0` in `f64`.
const SATURATE: f64 = 37.5;

pub(crate) fn sidak<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_unsorted_slice(p, explicit_n, |p, n, n_non_nan| {
        let saturate_p = saturate_threshold(n);
        if n_non_nan == p.len() {
            for x in p.iter_mut() {
                sidak_scale_element(x, n, saturate_p);
            }
        } else {
            for x in p.iter_mut() {
                if !x.is_nan() {
                    sidak_scale_element(x, n, saturate_p);
                }
            }
        }
    })
}

pub(crate) fn sidak_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        let saturate_p = saturate_threshold(n);
        for slot in slots {
            sidak_scale_element(*slot, n, saturate_p);
        }
    })
}

#[inline]
fn saturate_threshold(n: usize) -> f64 {
    (SATURATE / (n as f64)) * (1.0 + 4.0 * f64::EPSILON)
}

#[inline]
fn sidak_scale_element<T: Float>(p: &mut T, n: usize, saturate_p: f64) {
    let value: f64 = (*p).into();
    if value > saturate_p {
        *p = T::ONE;
    } else if value > 0.0 {
        *p = T::from_f64(sidak_scale(value, n));
    }
}

/// Evaluates `1 - (1 - p)^exp` for `p` in `[0.0, 1.0]` and integer `exp >= 1`.
///
/// Read the bits of `exp` from left to right. Start with exponent 1 and
/// value `p`. Each bit doubles the exponent, then a set bit adds one.
/// Updating the adjusted value directly avoids subtracting nearly equal
/// numbers when `p` is small.
pub(super) fn sidak_scale(p: f64, exp: usize) -> f64 {
    if p == 0.0 || exp <= 1 {
        return p;
    }
    let product = p * exp as f64;
    if p >= 1.0 || product > SATURATE {
        return 1.0;
    }

    // The correction to p * exp is at most (p * exp)^2 / 2. Here
    // it is less than half the spacing between p and the next f64.
    if product * (exp as f64) < f64::EPSILON / 4.0 {
        return sidak_tiny(p, exp);
    }

    let mut adjusted = TwoFloat::from(p);
    for bit in (0..exp.ilog2()).rev() {
        // Doubling the exponent gives 2 * adjusted - adjusted².
        // Keep the subtraction error and the first-order correction from lo.
        let twice = 2.0 * adjusted.hi();
        let square = TwoFloat::new_mul(adjusted.hi(), adjusted.hi());
        let difference = twice - square.hi();
        let residual = ((twice - difference) - square.hi()) - square.lo();
        adjusted = TwoFloat::new_add(difference, residual + (2.0 - twice) * adjusted.lo());

        if exp & (1 << bit) != 0 {
            adjusted += p * (1.0 - adjusted);
        }
    }

    // Reserve 64 EPSILON² per exponent bit for accumulated rounding errors.
    // Recompute only if the two ends of this interval round differently.
    let margin = adjusted.hi() * (64.0 * f64::from(usize::BITS) * f64::EPSILON * f64::EPSILON);
    let lower = adjusted.hi() + (adjusted.lo() - margin);
    let upper = adjusted.hi() + (adjusted.lo() + margin);
    if lower.to_bits() == upper.to_bits() {
        lower
    } else {
        sidak_near_midpoint(p, exp)
    }
}

/// The exact product is a multiple of the spacing at `p`. The correction
/// can therefore affect rounding only when the product is exactly halfway.
/// In that case the adjusted value is just below the midpoint.
#[cold]
fn sidak_tiny(p: f64, exp: usize) -> f64 {
    const FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;

    // A subnormal uses the first normal exponent without its implicit 1.
    let bits = p.to_bits();
    let exponent = (bits >> FRACTION_BITS).max(1);
    let significand = bits - ((exponent - 1) << FRACTION_BITS);
    let product = u128::from(significand) * (exp as u128);
    let shift = (u128::BITS - product.leading_zeros()).saturating_sub(f64::MANTISSA_DIGITS);

    // Adding just under half a step rounds up only above the midpoint.
    let half = (1_u128 << shift) >> 1;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the rounded value fits in 54 bits"
    )]
    let rounded = ((product + half.saturating_sub(1)) >> shift) as u64;
    // Addition also carries a rounded significand into the next exponent.
    f64::from_bits(((exponent - 1 + u64::from(shift)) << FRACTION_BITS) + rounded)
}

/// Compute `1 - (1 - p)^exp` with 320 fractional bits on the stack.
/// Each product discards less than 2^-320, so the accumulated absolute
/// error is below `exp * 2^-320`, at most 2^-256 on 64-bit targets.
#[cold]
fn sidak_near_midpoint(p: f64, exp: usize) -> f64 {
    const WORDS: usize = 5;
    const RADIX: f64 = (1_u128 << u64::BITS) as f64;
    // Each integer represents its value divided by 2^320, low word first.
    type Fraction = [u64; WORDS];

    fn one_minus(mut value: Fraction) -> Fraction {
        // Subtract the numerator from 2^320 by inverting all bits and adding 1.
        let mut carry = true;
        for word in &mut value {
            (*word, carry) = (!*word).overflowing_add(u64::from(carry));
        }
        value
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "split the 128-bit product into two 64-bit words"
    )]
    fn multiply(left: Fraction, right: Fraction) -> Fraction {
        let mut product = [0_u64; 2 * WORDS];
        for (i, a) in left.into_iter().enumerate() {
            let mut carry = 0;
            for (j, b) in right.into_iter().enumerate() {
                let sum = u128::from(a) * u128::from(b) + u128::from(product[i + j]) + carry;
                product[i + j] = sum as u64;
                carry = sum >> u64::BITS;
            }
            product[i + WORDS] = carry as u64;
        }
        // Discard the low half to restore the original scale.
        core::array::from_fn(|i| product[WORDS + i])
    }

    // The tiny-input branch already handled p * exp² < 2^-54.
    // With exp < 2^64, p needs at most 234 fractional bits here.
    let mut digits = [0; WORDS];
    let mut rest = p;
    for word in digits.iter_mut().rev() {
        rest *= RADIX;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "extract the integer part of a nonnegative value below 2^64"
        )]
        {
            *word = rest as u64;
        }
        rest -= *word as f64;
    }

    let base = one_minus(digits);
    let mut power = base;
    for bit in (0..exp.ilog2()).rev() {
        power = multiply(power, power);
        if exp & (1 << bit) != 0 {
            power = multiply(power, base);
        }
    }
    if power == [0; WORDS] {
        return 1.0;
    }
    let value = one_minus(power);

    // Since p * exp is at least about 2^-118, the leading bit is in the
    // top two words. Save one bit for any discarded nonzero digits so
    // the conversion to f64 can distinguish an exact tie from a near tie.
    let top = WORDS - 1 - usize::from(value[WORDS - 1] == 0);
    let has_remainder = value[..top - 1].iter().any(|&word| word != 0);
    let leading = (u128::from(value[top]) << u64::BITS)
        | u128::from(value[top - 1])
        | u128::from(has_remainder);
    let scale = if top == WORDS - 1 {
        RADIX * RADIX
    } else {
        RADIX * RADIX * RADIX
    };
    leading as f64 / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidak_distinguishes_near_and_exact_midpoints() {
        // Just below 0.5, the exact result is 0.75 - 2^-54 - 2^-108.
        // Dropping the last term rounds to 0.75 instead of its predecessor.
        let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
        assert_eq!(sidak_scale(below_half, 2).to_bits(), 0.75_f64.to_bits() - 1);

        let above_quarter = f64::from_bits(0.25_f64.to_bits() + 1);
        assert_eq!(
            sidak_scale(above_quarter, 2).to_bits(),
            0.4375_f64.to_bits() + 1
        );

        // An exact tie at 1 - 2^-54 rounds to the even neighbor, 1.
        let tie = 1.0 - 1.0 / f64::from(1_u32 << 27);
        assert_eq!(sidak_scale(tie, 2).to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn sidak_near_midpoint_matches_exact_integer_powers() {
        // For p = numerator / 16, both powers fit in u128 through exp = 31.
        // Dividing by a power of two preserves the rounding of the numerator.
        for exp in 2..=31 {
            let denominator = 16_u128.pow(exp);
            for numerator in 1..16_u128 {
                let p = numerator as f64 / 16.0;
                let adjusted = denominator - (16 - numerator).pow(exp);
                let expected = adjusted as f64 / denominator as f64;
                let got = sidak_near_midpoint(p, exp as usize);
                assert_eq!(got.to_bits(), expected.to_bits(), "p = {p}, exp = {exp}");
            }
        }
    }

    #[test]
    fn sidak_retains_small_corrections_across_power_steps() {
        // Reference values rounded once from the exact rational power.
        for (p, exp, expected) in [
            // These lose one step without the product error in the square
            // and in the odd-exponent increment, respectively.
            (3.0 / 16.0, 27, 0.996_325_223_075_634_4_f64),
            (5.0 / 32.0, 13, 0.890_155_272_474_487_4),
            (8.881_784_197_001_256e-16, 5, 4.440_892_098_500_621e-15),
            (8.881_784_197_001_268e-16, 14, 1.243_449_787_580_170_4e-14),
        ] {
            assert_eq!(sidak_scale(p, exp).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn sidak_breaks_product_ties_toward_the_smaller_value() {
        // The product lies exactly halfway. Subtracting even a tiny p²
        // correction makes the smaller neighbor strictly closer.
        for p in [
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::from_bits(0x3b80_0000_0000_0001),
        ] {
            assert_eq!(sidak_scale(p, 3).to_bits(), (3.0 * p).to_bits() - 1);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sidak_keeps_low_bits_of_large_exponents() {
        let count = 1_usize << f64::MANTISSA_DIGITS;
        let p = f64::from_bits(0x394f_ffff_ffff_ffff);
        assert_eq!(sidak_scale(p, count + 1).to_bits(), 0x3c9f_ffff_ffff_ffff);
        // (count + 3) times the smallest positive f64 is halfway between
        // two neighbors whose spacing is twice the input.
        assert_eq!(
            sidak_scale(f64::from_bits(1), count + 3).to_bits(),
            0x0020_0000_0000_0001
        );
    }

    #[test]
    fn sidak_slice_matches_iter_across_chunk_boundaries() {
        let mut slice = [0.9_f64; 130];
        slice[64] = f64::from_bits(0x7ff8_0000_0000_0042);
        slice[128] = f64::from_bits(0x394f_ffff_ffff_ffff);
        slice[129] = -0.0;
        let mut iter = slice;

        sidak(&mut slice, None).unwrap();
        sidak_iter(iter.iter_mut(), None).unwrap();
        assert_eq!(slice.map(f64::to_bits), iter.map(f64::to_bits));
        assert_eq!(slice[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(slice[64].to_bits(), 0x7ff8_0000_0000_0042);
        assert_eq!(slice[129].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn sidak_matches_closed_form() {
        // n = 4: 1 - (1 - p)^4 for p in [0.0, 0.2, 0.5, 1.0].
        let input = [0.0_f64, 0.2, 0.5, 1.0];
        let want = [0.0, 0.5904, 0.9375, 1.0];

        let mut via_iter = input;
        sidak_iter(via_iter.iter_mut(), None).expect("valid p-values");
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        sidak(&mut via_slice, None).expect("valid p-values");
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn sidak_slice_preserves_nans() {
        // n = 2: 1 - 0.5^2 = 0.75, 1 - 0.8^2 = 0.36.
        let mut p = [0.5_f64, f64::NAN, 0.2];
        sidak(&mut p, None).expect("valid p-values");
        assert!((p[0] - 0.75).abs() <= 1e-15);
        assert!(p[1].is_nan());
        assert!((p[2] - 0.36).abs() <= 1e-15);
    }

    #[test]
    fn sidak_avoids_small_p_cancellation_f64() {
        // 1 - (1 - 1e-12)^10 = 1e-11 - 4.5e-23 + ...
        let mut p = [1e-12_f64];
        sidak(&mut p, Some(10)).expect("valid p-values");
        let want = 9.999_999_999_955e-12_f64;
        assert!(
            (p[0] - want).abs() <= 1e-26,
            "got {:.17e}, want {:.17e}",
            p[0],
            want
        );
    }

    #[test]
    fn sidak_avoids_small_p_underflow_f32() {
        // Naive `1.0_f32 - (1.0 - 1e-9)^10` underflows to 0.0 in f32.
        let mut p = [1e-9_f32];
        sidak(&mut p, Some(10)).expect("valid f32");
        assert!((p[0] - 1e-8_f32).abs() <= 1e-14_f32, "got {:.8e}", p[0]);
    }
}
