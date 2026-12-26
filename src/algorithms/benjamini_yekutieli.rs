use crate::two_float::TwoFloat;
use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan, scale_p, upper_bound};

pub(crate) fn benjamini_yekutieli<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_yekutieli_impl)
}

fn benjamini_yekutieli_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // Keep the correction to the harmonic number through multiplication by n.
    // Rounding it first can change the final adjusted p-value by one step.
    let scale = harmonic_number(n) * (n as f64);

    let lp = slots.len();
    let mut running_min = 1.0_f64;
    let mut bound = upper_bound(running_min);
    // Benjamini & Yekutieli (2001): reverse cumulative min of `(p * scale) / rank`,
    // capped at `1.0`, where `scale = harmonic_number(n) * n`.
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = (lp - step) as f64;
            let p: f64 = (**slot).into();
            if p * scale.hi() <= bound * rank {
                running_min = min_non_nan(running_min, scale_p(p, scale, rank.into()));
                bound = upper_bound(running_min);
            }
        }
        **slot = T::from_f64(running_min);
    }
}

/// Returns the rounded sum `1 + 1/2 + ... + 1/n` and its correction.
fn harmonic_number(n: usize) -> TwoFloat {
    const DIRECT_SUM_LIMIT: usize = 64;
    // Build the short sums at compile time so small inputs pay for one lookup.
    static SMALL: [TwoFloat; DIRECT_SUM_LIMIT + 1] = {
        let mut sums = [TwoFloat::ZERO; DIRECT_SUM_LIMIT + 1];
        let mut k = 1;
        while k <= DIRECT_SUM_LIMIT {
            sums[k] = sums[k - 1].add(TwoFloat::new_div(1.0, k as f64));
            k += 1;
        }
        sums
    };

    if n <= DIRECT_SUM_LIMIT {
        SMALL[n]
    } else {
        harmonic_asymptotic(n)
    }
}

/// For large `n`, the Euler–Maclaurin expansion approximates the sum of
/// reciprocals with `ln(n)`, Euler's constant and terms through `1/n^10`.
/// See [NIST, Eq. 5.4.14](https://dlmf.nist.gov/5.4#E14) and
/// [Eq. 5.11.2](https://dlmf.nist.gov/5.11#E2).
fn harmonic_asymptotic(n: usize) -> TwoFloat {
    // The second component is the part lost when rounding Euler's constant to f64.
    const GAMMA: TwoFloat = TwoFloat::new_add(0.577_215_664_901_532_9, -4.942_915_152_430_645e-18);

    let x = n as f64;
    // Euler–Maclaurin starts with 1/(2n) - 1/(12n^2). Only the smaller
    // terms, starting at 1/(120n^4), are evaluated in a single f64.
    let inv = TwoFloat::new_div(1.0, x);
    let inv2 = inv * inv;
    let inv2_hi = inv2.hi();
    let first = 0.5 * inv;
    let second = inv2 / -12.0;
    let rest = inv2_hi
        * inv2_hi
        * (1.0 / 120.0 - inv2_hi * (1.0 / 252.0 - inv2_hi * (1.0 / 240.0 - inv2_hi / 132.0)));
    TwoFloat::from(x).ln() + GAMMA + (first + second + rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn by_applies_harmonic_scaled_reverse_cummin() {
        // `harmonic_number(4) = 25/12`.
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
    }

    #[test]
    fn harmonic_number_matches_small_and_cutoff_values() {
        // Direct-sum branch (n <= 64) and the first asymptotic point (n = 65).
        for (n, expected) in [
            (1, 1.0_f64),
            (2, 1.5),
            (4, 2.083_333_333_333_333_5), // 25 / 12
            (64, 4.743_890_903_705_769),  // last direct-sum n
            (65, 4.759_275_519_090_385),  // first asymptotic n
        ] {
            assert_eq!(
                harmonic_number(n).hi().to_bits(),
                expected.to_bits(),
                "n={n}"
            );
        }
    }

    #[test]
    fn harmonic_number_matches_high_precision_asymptotic_values() {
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
                harmonic_number(n).hi().to_bits(),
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
        // In subnormal steps, `harmonic_number(66) * 66 / 2 * 3885` rounds to 612_105.
        let mut p = [f64::from_bits(3885); 2];
        benjamini_yekutieli(p.iter_mut(), Some(66)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [612_105; 2]);
    }

    #[test]
    fn harmonic_number_stays_within_one_ulp_of_compensated_sum_past_cutoff() {
        // Use the FastTwoSum reference `sum + comp` to check `harmonic_number(k)`
        // across the asymptotic branch (k = 65..=4096), plus the cutoff boundary k = 64.
        let mut sum = 1.0_f64;
        let mut comp = 0.0_f64;
        for k in 2..=4096_usize {
            let term = 1.0_f64 / (k as f64);
            let next = sum + term;
            comp += (sum - next) + term;
            sum = next;
            if k == 64 {
                let ulps = harmonic_number(64)
                    .hi()
                    .to_bits()
                    .abs_diff(harmonic_asymptotic(64).hi().to_bits());
                assert!(ulps <= 1, "cutoff k=64 ulps={ulps}");
            } else if k > 64 {
                let reference = sum + comp;
                let got = harmonic_number(k).hi();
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

    #[test]
    fn by_handles_usize_max_in_constant_time() {
        let inv_n = 1.0 / (usize::MAX as f64);
        let mut extreme = [0.01 * inv_n, inv_n];
        benjamini_yekutieli(extreme.iter_mut(), Some(usize::MAX)).expect("valid p-values");
        assert!(0.0 < extreme[0] && extreme[0] < 1.0);
        assert_eq!(extreme[1].to_bits(), 1.0_f64.to_bits());
    }
}
