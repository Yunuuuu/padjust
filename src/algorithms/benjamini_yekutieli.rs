use core::f64::consts::SQRT_2;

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
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // Benjamini & Yekutieli (2001): adj_(k) = min(1, min_{r >= k} (H_n * n / r) * p_(r))
        let rank = (lp - step) as f64;
        let p: f64 = (**slot).into();
        running_min = min_non_nan(running_min, (qn / rank) * p);
        **slot = T::from_f64(running_min);
    }
}

/// Computes the harmonic number `H_n = sum_{k=1..=n} (1 / k)` in `f64`.
fn harmonic_number(n: usize) -> f64 {
    /// Use `Fast2Sum` up to `n = 64`, then switch to the O(1) Euler–Maclaurin
    /// expansion. For `n >= 64`, the first omitted remainder `1 / (240 * n^8)`
    /// is <= 1.5e-17 (far below half an `f64` ULP), keeping the error within
    /// 1 ULP (unit in the last place: the gap between two adjacent representable
    /// `f64` values, i.e. at most 1 least-significant significand bit, relative
    /// error ~2.2e-16).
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

/// Euler–Maclaurin
/// Evaluates `H_n` in O(1) time via Euler–Maclaurin with a Cody–Waite split
/// `no_std` natural logarithm. Accurate to <= 1 ULP (at most one adjacent
/// `f64` step / 1 LSB of the 53-bit significand) for all `n >= 64`.
fn harmonic_asymptotic(n: usize) -> f64 {
    // High/low split of ln(2) with 21 trailing zero bits in `LN2_HI` so
    // `exp * LN2_HI` is exact for all finite `usize` exponents (|exp| <= 65).
    const LN2_HI: f64 = f64::from_bits(core::f64::consts::LN_2.to_bits() & !0x001F_FFFF);
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    // High/low split of the Euler–Mascheroni constant gamma.
    const GAMMA_HI: f64 = 0.577_215_664_901_532_9;
    const GAMMA_LO: f64 = -4.942_915_152_430_645e-18;

    let x = n as f64;
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023;
    let mut m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1023_u64 << 52));
    if m >= SQRT_2 {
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
    let ln_m = 2.0 * t + (2.0 * t * t2) * poly;

    let ef = f64::from(exp);
    let hi = ef * LN2_HI;
    let lo = ef * LN2_LO + ln_m;

    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let tail = 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
    hi + (GAMMA_HI + (lo + GAMMA_LO + tail))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_sorted(sorted_input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = sorted_input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        benjamini_yekutieli_impl(&mut slots, n);
        buf
    }

    #[test]
    fn matches_harmonic_scaled_bh_and_preserves_large_n_precision() {
        // H_4 = 1 + 1/2 + 1/3 + 1/4 = 25/12.
        let h4 = 25.0_f64 / 12.0;
        let got = run_sorted(&[0.01, 0.04, 0.1, 0.5], 4);
        let want = [
            (h4 * 4.0 * 0.01).min(1.0),
            (h4 * 2.0 * 0.04).min(1.0),
            (h4 * (4.0 / 3.0) * 0.1).min(1.0),
            (h4 * 0.5).min(1.0),
        ];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // Fast2Sum precision check at n = 1000.
        let large = run_sorted(&[1e-5, 1e-4, 1e-3], 1000);
        let want_large: [f64; 3] = [0.074_854_708_605_503_46, 0.374_273_543_027_517_25, 1.0];
        for (g, w) in large.iter().zip(want_large) {
            assert_eq!(g.to_bits(), w.to_bits());
        }

        // Asymptotic expansion matches Fast2Sum to <= 1 ULP across the handoff boundary.
        let mut sum = 1.0_f64;
        let mut comp = 0.0_f64;
        for k in 2..=4096_usize {
            let term = 1.0_f64 / (k as f64);
            let next = sum + term;
            comp += (sum - next) + term;
            sum = next;
            if k >= 64 {
                let exact = sum + comp;
                let approx = harmonic_asymptotic(k);
                let ulps = exact.to_bits().abs_diff(approx.to_bits());
                assert!(
                    ulps <= 1,
                    "k={k}: exact={exact:.17e}, approx={approx:.17e}, ulps={ulps}"
                );
            }
        }

        // Huge n runs in O(1) time and preserves f32 precision (matches f64).
        let n_big = 100_000_000_usize;
        let mut p32 = [2.7e-11_f32];
        let mut slots32: Vec<&mut f32> = p32.iter_mut().collect();
        benjamini_yekutieli_impl(&mut slots32, n_big);

        let mut p64 = [f64::from(2.7e-11_f32)];
        let mut slots64: Vec<&mut f64> = p64.iter_mut().collect();
        benjamini_yekutieli_impl(&mut slots64, n_big);

        #[expect(
            clippy::cast_possible_truncation,
            reason = "compare single-rounded f64 reference against f32 output"
        )]
        let want32 = p64[0] as f32;
        assert_eq!(p32[0].to_bits(), want32.to_bits());
        assert!((p32[0] - 0.051_294_32_f32).abs() <= 1e-6_f32);

        // Extreme n near usize::MAX must complete instantaneously and stay finite in [0, 1].
        let extreme = run_sorted(&[1e-22, 1e-18], usize::MAX);
        assert!((0.0..=1.0).contains(&extreme[0]) && extreme[0] > 0.0);
        assert_eq!(extreme[1].to_bits(), 1.0_f64.to_bits());
    }
}
