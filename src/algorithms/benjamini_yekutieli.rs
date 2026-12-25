use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

pub(crate) fn benjamini_yekutieli<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_yekutieli_impl)
}

fn benjamini_yekutieli_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    let qn = harmonic_number(n) * (n as f64);

    let lp = slots.len();
    let mut running_min = 1.0_f64;
    // Benjamini & Yekutieli (2001): reverse cumulative min of `(qn / rank) * p`,
    // capped at `1.0`, where `qn = harmonic_number(n) * n`.
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        let rank = (lp - step) as f64;
        let p: f64 = (**slot).into();
        running_min = min_non_nan(running_min, (qn / rank) * p);
        **slot = T::from_f64(running_min);
    }
}

/// Computes the harmonic number `H_n = sum_{k=1..=n} (1 / k)` in `f64`.
fn harmonic_number(n: usize) -> f64 {
    // The first omitted Euler–Maclaurin term is 1 / (240 * n^8).
    const DIRECT_SUM_LIMIT: usize = 64;

    if n <= DIRECT_SUM_LIMIT {
        // Fast2Sum (valid since `sum >= 1.0 > term` for k >= 2).
        let mut sum = 1.0_f64;
        let mut comp = 0.0_f64;
        for k in 2..=n {
            let term = 1.0_f64 / (k as f64);
            let next = sum + term;
            comp += (sum - next) + term;
            sum = next;
        }
        sum + comp
    } else {
        harmonic_asymptotic(n)
    }
}

/// Evaluate `H_n` in constant time with Euler–Maclaurin and a range-reduced log.
fn harmonic_asymptotic(n: usize) -> f64 {
    // Truncate both high parts so exp * LN2_HI + GAMMA_HI is exact.
    const LN2_HI: f64 = f64::from_bits(core::f64::consts::LN_2.to_bits() & !0x001F_FFFF);
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    const GAMMA_HI: f64 = 0.577_215_664_787_218;
    const GAMMA_LO: f64 = 1.143_148_859_437_313_3e-10;

    let x = n as f64;
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023;
    let mut m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1023_u64 << 52));
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }

    // `m` lies in `[sqrt(0.5), sqrt(2)]`, so `|t| <= 3 - 2*sqrt(2) ≈ 0.1716`
    // and the degree-19 odd series for `ln(m) = 2 * atanh(t)` converges past f64 precision.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut poly = 1.0 / 19.0;
    for denom in [17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        poly = 1.0 / denom + t2 * poly;
    }
    let ln_tail = (2.0 * t * t2) * poly;

    let ef = f64::from(exp);
    let hi = ef * LN2_HI + GAMMA_HI;
    let lo = ef * LN2_LO + GAMMA_LO;

    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let tail = 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));

    // Recover the rounding error of the leading sum before adding the smaller terms.
    let sum = hi + 2.0 * t;
    let residual = (hi - sum) + 2.0 * t;
    sum + (ln_tail + (lo + tail + residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn by_applies_harmonic_scaled_reverse_cummin() {
        // n = 4 => H_4 = 25/12.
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
            assert_eq!(harmonic_number(n).to_bits(), expected.to_bits(), "n={n}");
        }
    }

    #[test]
    fn harmonic_number_matches_high_precision_asymptotic_values() {
        // Exact H_n = sum_{k=1..=n} (1 / k) rounded once to f64.
        // Each n sits near a ±0.5 ULP midpoint, so dropping the leading-sum residual
        // in `harmonic_asymptotic` pushes it across the rounding boundary by 1 ULP.
        for (n, expected) in [
            (116, 5.335_110_007_857_328_f64), // 5.33511000785732878 (+0.466 ULP)
            (703, 7.133_283_625_645_956),     // 7.13328362564595561 (-0.413 ULP)
            (1041, 7.525_632_964_014_845),    // 7.52563296401484430 (-0.472 ULP)
            (1085, 7.567_011_689_581_245),    // 7.56701168958124579 (+0.473 ULP)
            (1260, 7.716_479_437_753_754),    // 7.71647943775375339 (-0.438 ULP)
            (15_024, 10.194_653_146_065_585), // 10.19465314606558600 (+0.480 ULP)
        ] {
            assert_eq!(harmonic_number(n).to_bits(), expected.to_bits(), "n={n}");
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
        // n = 66 uses `harmonic_asymptotic`; exact `H_66 * 66 / 2 * 3885` rounds to 612_105 ULPs.
        let mut p = [f64::from_bits(3885); 2];
        benjamini_yekutieli(p.iter_mut(), Some(66)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [612_105; 2]);
    }

    #[test]
    fn harmonic_number_stays_within_one_ulp_of_compensated_sum_past_cutoff() {
        // Build an incremental Fast2Sum reference H_k and check `harmonic_number(k)`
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
                    .to_bits()
                    .abs_diff(harmonic_asymptotic(64).to_bits());
                assert!(ulps <= 1, "cutoff k=64 ulps={ulps}");
            } else if k > 64 {
                let reference = sum + comp;
                let got = harmonic_number(k);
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
        // Computing H_1e8 in f32 loses ~8% accuracy (~0.04699); f64 arithmetic yields 0.05129432.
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
