use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

pub(crate) fn hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hochberg_impl)
}

pub(super) fn hochberg_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    let lp = slots.len();
    let base = n - lp + 1;
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // Hochberg (1988): adj_(k) = min(1, min_{r >= k} (n - r + 1) * p_(r))
        let factor = (base + step) as f64;
        let p: f64 = (**slot).into();
        running_min = min_non_nan(running_min, factor * p);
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
        hochberg_impl(&mut slots, n);
        buf
    }

    #[test]
    fn enforces_reverse_cummin_and_supports_larger_n() {
        // Reverse pass: 1 * 0.05 = 0.05; 2 * 0.04 = 0.08 -> pulled down to 0.05; 3 * 0.01 = 0.03
        let got = run_sorted(&[0.01, 0.04, 0.05], 3);
        let want = [0.03, 0.05, 0.05];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp: multipliers are (5 - 2 + 1) = 4 for largest, 5 for smallest.
        let padded = run_sorted(&[0.05, 0.3], 5);
        assert!((padded[0] - 0.25).abs() <= 1e-15);
        assert!((padded[1] - 1.0).abs() <= 1e-15);
    }
}
