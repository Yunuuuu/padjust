use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

pub(crate) fn benjamini_hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, benjamini_hochberg_impl)
}

pub(super) fn benjamini_hochberg_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    let lp = slots.len();
    let nf = n as f64;
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // Benjamini & Hochberg (1995): adj_(k) = min(1, min_{r >= k} (n / r) * p_(r))
        let rank = (lp - step) as f64;
        let p: f64 = (**slot).into();
        running_min = min_non_nan(running_min, (nf / rank) * p);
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
        benjamini_hochberg_impl(&mut slots, n);
        buf
    }

    #[test]
    fn applies_rank_scaling_plateau_and_padding() {
        // Reverse: 4/4*0.04=0.04, 4/3*0.035=0.0466->0.04, 4/2*0.03=0.06->0.04, 4/1*0.005=0.02
        let got = run_sorted(&[0.005, 0.03, 0.035, 0.04], 4);
        let want = [0.02, 0.04, 0.04, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // Ties receive identical adjusted values.
        let ties = run_sorted(&[0.02, 0.02, 0.02], 3);
        assert!((ties[0] - 0.02).abs() <= 1e-15);
        assert_eq!(ties[0].to_bits(), ties[1].to_bits());
        assert_eq!(ties[1].to_bits(), ties[2].to_bits());

        // n > lp: 6/2 * 0.1 = 0.3, 6/1 * 0.04 = 0.24
        let padded = run_sorted(&[0.04, 0.1], 6);
        assert!((padded[0] - 0.24).abs() <= 1e-15);
        assert!((padded[1] - 0.3).abs() <= 1e-15);
    }
}
