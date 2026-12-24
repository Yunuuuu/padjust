use crate::{Error, Float};

use super::{apply_sorted_iter, clamp_one, max_non_nan};

pub(crate) fn holm<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, holm_impl)
}

fn holm_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // Holm (1979): adj_(k) = min(1, max_{r <= k} (n - r + 1) * p_(r))
    let mut running_max = 0.0_f64;
    for (step, slot) in slots.iter_mut().enumerate() {
        let factor = (n - step) as f64;
        let p: f64 = (**slot).into();
        running_max = max_non_nan(running_max, factor * p);
        **slot = T::from_f64(clamp_one(running_max));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_sorted(sorted_input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = sorted_input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        holm_impl(&mut slots, n);
        buf
    }

    #[test]
    fn enforces_monotone_cummax_and_supports_larger_n() {
        // 3 * 0.01 = 0.03; 2 * 0.012 = 0.024 -> held up to 0.03 by cummax; 1 * 0.04 = 0.04
        let got = run_sorted(&[0.01, 0.012, 0.04], 3);
        let want = [0.03, 0.03, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp and upper clamping: 5 * 0.1 = 0.5, 4 * 0.3 = 1.2 -> 1.0
        let padded = run_sorted(&[0.1, 0.3], 5);
        assert!((padded[0] - 0.5).abs() <= 1e-15);
        assert!((padded[1] - 1.0).abs() <= 1e-15);
    }
}
