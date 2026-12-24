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
    // Fast2Sum in `f64` (valid since `sum >= 1.0 > term` for k >= 2) computes
    // H_n = sum_{k=1..=n} (1 / k) accurately even when `T` is `f32` and `n` is large.
    let mut sum = 1.0_f64;
    let mut comp = 0.0_f64;
    for k in 2..=n {
        let term = 1.0_f64 / (k as f64);
        let next = sum + term;
        comp += (sum - next) + term;
        sum = next;
    }
    let qn = (sum + comp) * (n as f64);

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

        // Large-n f32 precision must match f64 rather than drifting in f32 harmonic sum.
        let n_big = 2_000_000_usize;
        let mut p32 = [1.5e-9_f32];
        let mut slots32: Vec<&mut f32> = p32.iter_mut().collect();
        benjamini_yekutieli_impl(&mut slots32, n_big);

        let mut p64 = [f64::from(1.5e-9_f32)];
        let mut slots64: Vec<&mut f64> = p64.iter_mut().collect();
        benjamini_yekutieli_impl(&mut slots64, n_big);

        let rel_err = (f64::from(p32[0]) - p64[0]).abs() / p64[0];
        assert!(
            rel_err < 1e-6,
            "f32={} vs f64={} (rel_err={rel_err:.3e})",
            p32[0],
            p64[0]
        );
    }
}
