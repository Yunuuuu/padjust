use crate::fma::fma;
use crate::two_float::TwoFloat;
use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::benjamini_hochberg::{benjamini_hochberg_ratio, benjamini_hochberg_scale};

const DIRECT_SUM_LIMIT: usize = 64;

pub(crate) fn benjamini_yekutieli<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_yekutieli_impl)
}

fn benjamini_yekutieli_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    if slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }
    if n <= DIRECT_SUM_LIMIT {
        // For n <= 64, the reduced numerator (<= 90 bits) and denominator
        // (<= 82 bits) of `n * H_n` are exact in `TwoFloat`, avoiding
        // cumulative harmonic-sum rounding error on small-n midpoints.
        let (scale, denom_scale) = small_scale_ratio(n);
        benjamini_hochberg_ratio::<T, false>(slots, scale, denom_scale, 1.0);
    } else {
        // Keep the correction to the harmonic number through multiplication by n.
        // Rounding it first can change the final adjusted p-value by one step.
        benjamini_hochberg_scale(slots, harmonic_asymptotic(n) * n, 1.0);
    }
}

/// Returns the exact reduced rational `(num, den)` for `n * H_n` (`n <= 64`)
/// as a pair of `TwoFloat`s.
fn small_scale_ratio(n: usize) -> (TwoFloat, TwoFloat) {
    const fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    const fn u128_to_two_float(value: u128) -> TwoFloat {
        const LOW_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        const LOW_MASK: u128 = (1_u128 << LOW_BITS) - 1;
        const SCALE: f64 = (1_u64 << LOW_BITS) as f64;
        let hi = ((value >> LOW_BITS) as f64) * SCALE;
        let lo = (value & LOW_MASK) as f64;
        TwoFloat::new_add(hi, lo)
    }

    // Build exact reduced `k * H_k` ratios at compile time (intermediate values
    // stay under 2^93, well within u128, and reduced terms fit in 90 / 82 bits).
    static SMALL_SCALE: [(TwoFloat, TwoFloat); DIRECT_SUM_LIMIT + 1] = {
        let mut ratios = [(TwoFloat::ZERO, TwoFloat::ONE); DIRECT_SUM_LIMIT + 1];
        let mut num = 0_u128;
        let mut den = 1_u128;
        let mut k = 1_usize;
        while k <= DIRECT_SUM_LIMIT {
            let ku = k as u128;
            let g = gcd(den, ku);
            let step = ku / g;
            let next_num = num * step + den / g;
            let next_den = den * step;
            let g2 = gcd(next_num, next_den);
            num = next_num / g2;
            den = next_den / g2;

            let gk = gcd(ku, den);
            ratios[k] = (
                u128_to_two_float(num * (ku / gk)),
                u128_to_two_float(den / gk),
            );
            k += 1;
        }
        ratios
    };

    SMALL_SCALE[n]
}

/// For large `n`, the Euler–Maclaurin expansion approximates the sum of
/// reciprocals with `ln(n)`, Euler's constant and terms through `1/n^16`.
/// See [NIST, Eq. 5.4.14](https://dlmf.nist.gov/5.4#E14) and
/// [Eq. 5.11.2](https://dlmf.nist.gov/5.11#E2).
fn harmonic_asymptotic(n: usize) -> TwoFloat {
    // The second component is the part lost when rounding Euler's constant to f64.
    const GAMMA: TwoFloat = TwoFloat::new_add(0.577_215_664_901_532_9, -4.942_915_152_430_645e-18);

    let x = TwoFloat::from(n);
    // Keep terms through 1/(252 n^6) in TwoFloat so even at n = 65 the
    // asymptotic expansion reaches full ~106-bit precision (~1.5e-33 relative
    // truncation error after the 1/n^16 tail).
    let inv = TwoFloat::ONE / x;
    let inv2 = inv * inv;
    let inv4 = inv2 * inv2;
    let inv6 = inv4 * inv2;
    let inv2_hi = inv2.hi();
    let first = 0.5 * inv;
    let second = inv2 / -12.0;
    let third = inv4 / 120.0;
    let fourth = inv6 / -252.0;
    let tail = fma(-inv2_hi, 3617.0 / 8160.0, 1.0 / 12.0)
        .and_then(|t| fma(-inv2_hi, t, 691.0 / 32_760.0))
        .and_then(|t| fma(-inv2_hi, t, 1.0 / 132.0))
        .and_then(|t| fma(-inv2_hi, t, 1.0 / 240.0))
        .unwrap_or(
            1.0 / 240.0
                - inv2_hi
                    * (1.0 / 132.0
                        - inv2_hi
                            * (691.0 / 32_760.0
                                - inv2_hi * (1.0 / 12.0 - inv2_hi * (3617.0 / 8160.0)))),
        );
    let rest = inv4.hi() * inv4.hi() * tail;
    x.ln() + GAMMA + (first + second + (third + fourth + rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn by_applies_harmonic_scaled_reverse_cummin() {
        // `H_4 = 25/12`.
        // Reverse: (25/12)*1*0.6 = 1.25 -> 1.0; (25/12)*(4/3)*0.09 = 0.25;
        // (25/12)*2*0.09 = 0.375 -> pulled to 0.25; (25/12)*4*0.015 = 0.125.
        let mut p = [0.015_f64, 0.09, 0.09, 0.6];
        benjamini_yekutieli(p.iter_mut(), None).expect("valid p-values");
        let want = [0.125, 0.25, 0.25, 1.0];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn by_keeps_a_value_just_above_five_percent() {
        // At rank 1, the exact multiplier is 3 * (1 + 1/2 + 1/3) = 5.5.
        let mut p = [0.009_090_909_090_909_092_f64, 1.0, 1.0];
        let expected = p[0] * 5.5;
        benjamini_yekutieli(p.iter_mut(), None).expect("valid p-values");
        assert_eq!(p[0].to_bits(), expected.to_bits());
        assert!(p[0] > 0.05);

        // `0.13 * 5.5` lies on a midpoint that rounds up to `0.7150000000000001`.
        let mut exact_three = [0.13_f64, 1.0, 1.0];
        benjamini_yekutieli(exact_three.iter_mut(), None).expect("valid p-values");
        assert_eq!(
            exact_three[0].to_bits(),
            0.715_000_000_000_000_1_f64.to_bits()
        );

        // For `n = 6`, `6 * H_6 = 147 / 10` hits an exact half-ULP tie that must
        // round to even rather than drifting down from summed reciprocals.
        let mut exact_six = [1.447_980_186_938_660_5e-2_f64, 1.0, 1.0, 1.0, 1.0, 1.0];
        benjamini_yekutieli(exact_six.iter_mut(), None).expect("valid p-values");
        assert_eq!(
            exact_six[0].to_bits(),
            0.212_853_087_479_983_1_f64.to_bits()
        );
    }

    #[test]
    fn by_retains_the_log_correction_for_a_negative_quotient() {
        // At n = 100 the logarithm uses a negative quotient. Round the exact
        // fraction p[0] * 100 * (1 + 1/2 + ... + 1/100) only once.
        let mut p = [0.000_235_f64];
        benjamini_yekutieli(p.iter_mut(), Some(100)).expect("valid p-value");
        assert_eq!(p[0].to_bits(), 0.121_903_371_664_531_07_f64.to_bits());
    }

    #[test]
    fn by_matches_exact_values_at_n_1000() {
        let mut large = [1e-5_f64, 1e-4, 1e-3];
        benjamini_yekutieli(large.iter_mut(), Some(1000)).expect("valid p-values");
        let want_large: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
        for (g, w) in large.iter().zip(want_large) {
            assert_eq!(g.to_bits(), w.to_bits());
        }

        // At n = 65 (first asymptotic value), rank 3 sits ~4.36e-15 ULP above
        // the rounding midpoint; keeping Euler–Maclaurin accurate to ~106 bits
        // resolves the rounding direction.
        let mut at_65 = [0.0_f64, 0.0, 0.000_540_162_261_732_489_6];
        benjamini_yekutieli(at_65.iter_mut(), Some(65)).expect("valid p-values");
        assert_eq!(at_65[2].to_bits(), 0.055_700_255_619_665_164_f64.to_bits());
    }

    #[test]
    fn small_scale_and_asymptotic_match_expected_harmonic_values() {
        // Exact rational table (n <= 64): `num / (den * n)` equals `H_n`.
        for (n, expected) in [
            (1, 1.0_f64),
            (2, 1.5),
            (4, 2.083_333_333_333_333_5), // 25 / 12
            (64, 4.743_890_903_705_769),  // last exact-ratio n
        ] {
            let (num, den) = small_scale_ratio(n);
            assert_eq!(
                (num / (den * n)).hi().to_bits(),
                expected.to_bits(),
                "n={n}"
            );
        }
        // First asymptotic point (n = 65).
        assert_eq!(
            harmonic_asymptotic(65).hi().to_bits(),
            4.759_275_519_090_385_f64.to_bits()
        );
    }

    #[test]
    fn harmonic_asymptotic_matches_high_precision_values() {
        // Each `expected` is the exact sum of reciprocals through `1/n`, rounded once to f64.
        // These sums are close to the midpoint between adjacent f64 values.
        for (n, expected) in [
            (116, 5.335_110_007_857_328_f64), // 5.33511000785732878 (+0.466 ULP)
            (703, 7.133_283_625_645_956),     // 7.13328362564595561 (-0.413 ULP)
            (1041, 7.525_632_964_014_845),    // 7.52563296401484430 (-0.472 ULP)
            (1085, 7.567_011_689_581_245),    // 7.56701168958124579 (+0.473 ULP)
            (1260, 7.716_479_437_753_754),    // 7.71647943775375339 (-0.438 ULP)
            (15_024, 10.194_653_146_065_585), // 10.19465314606558600 (+0.480 ULP)
        ] {
            assert_eq!(
                harmonic_asymptotic(n).hi().to_bits(),
                expected.to_bits(),
                "n={n}"
            );
        }
    }

    #[test]
    fn by_preserves_negative_zero() {
        let mut values = [-0.0_f64];
        benjamini_yekutieli(values.iter_mut(), Some(65)).expect("valid p-value");
        assert!(values[0].is_sign_negative());
    }

    #[test]
    fn by_scales_subnormal_values() {
        // In subnormal steps, `H_66 * 66 / 2 * 3885` rounds to 612_105.
        let mut p = [f64::from_bits(3885); 2];
        benjamini_yekutieli(p.iter_mut(), Some(66)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [612_105; 2]);
    }

    #[test]
    fn harmonic_asymptotic_stays_within_one_ulp_of_compensated_sum_past_cutoff() {
        // Use the FastTwoSum reference `sum + comp` to check `harmonic_asymptotic(k)`
        // across the asymptotic branch (k = 65..=4096), plus the cutoff boundary k = 64.
        let mut sum = 1.0_f64;
        let mut comp = 0.0_f64;
        for k in 2..=4096_usize {
            let term = 1.0_f64 / (k as f64);
            let next = sum + term;
            comp += (sum - next) + term;
            sum = next;
            if k == 64 {
                let (num, den) = small_scale_ratio(64);
                let ulps = (num / (den * 64))
                    .hi()
                    .to_bits()
                    .abs_diff(harmonic_asymptotic(64).hi().to_bits());
                assert!(ulps <= 1, "cutoff k=64 ulps={ulps}");
            } else if k > 64 {
                let reference = sum + comp;
                let got = harmonic_asymptotic(k).hi();
                let ulps = reference.to_bits().abs_diff(got.to_bits());
                assert!(
                    ulps <= 1,
                    "k={k}: reference={reference:.17e}, got={got:.17e}, ulps={ulps}"
                );
            }
        }
    }

    #[test]
    fn by_preserves_f32_precision_for_large_n() {
        // Summing the reciprocals through `1/100_000_000` in f32 gives about 0.04699
        // for `p[0]` after adjustment, versus 0.05129432 with f64 arithmetic.
        let mut p = [2.7e-11_f32];
        benjamini_yekutieli(p.iter_mut(), Some(100_000_000)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.051_294_32_f32.to_bits());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn by_keeps_the_full_count_in_the_harmonic_number_and_scale() {
        // Rounding n in either ln(n) or the final multiplier gives 0.05.
        let n = (1_usize << f64::MANTISSA_DIGITS) + 89;
        let mut p = [1.487_675_593_060_804_9e-19_f64];
        benjamini_yekutieli(p.iter_mut(), Some(n)).expect("valid p-value");
        assert_eq!(p[0].to_bits(), 0.05_f64.to_bits() + 1);

        // Even when `n == 2^53` fits in `f64`, `H_n * n > 2^53` still needs large-scale rounding.
        let exact_limit = 1_usize << f64::MANTISSA_DIGITS;
        let mut boundary = [1.812_570_777_704_738e-19_f64];
        benjamini_yekutieli(boundary.iter_mut(), Some(exact_limit)).expect("valid p-value");
        assert_eq!(
            boundary[0].to_bits(),
            0.060_919_557_535_237_305_f64.to_bits()
        );
    }

    #[test]
    fn by_handles_usize_max_in_constant_time() {
        let inv_n = 1.0 / (usize::MAX as f64);
        let mut extreme = [0.01 * inv_n, inv_n];
        benjamini_yekutieli(extreme.iter_mut(), Some(usize::MAX)).expect("valid p-values");
        assert!(0.0 < extreme[0] && extreme[0] < 1.0);
        assert_eq!(extreme[1].to_bits(), 1.0_f64.to_bits());
    }
}
