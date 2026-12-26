use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan, scale_p, upper_bound};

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
    let mut bound = upper_bound(running_min);
    // Benjamini & Hochberg (1995): reverse cumulative min of `(p * nf) / rank`, capped at `1.0`.
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = (lp - step) as f64;
            let p: f64 = (**slot).into();
            if p * nf <= bound * rank {
                running_min = min_non_nan(running_min, scale_p(p, nf.into(), rank.into()));
                bound = upper_bound(running_min);
            }
        }
        **slot = T::from_f64(running_min);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bh_applies_reverse_cummin_rank_scaling() {
        // Reverse: 4/4*0.04=0.04, 4/3*0.035=0.0466->0.04, 4/2*0.03=0.06->0.04, 4/1*0.005=0.02
        let mut got = [0.005_f64, 0.03, 0.035, 0.04];
        benjamini_hochberg(got.iter_mut(), None).expect("valid p-values");
        let want = [0.02, 0.04, 0.04, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn bh_assigns_identical_bits_to_ties() {
        let mut ties = [0.02_f64, 0.02, 0.02];
        benjamini_hochberg(ties.iter_mut(), None).expect("valid p-values");
        assert!((ties[0] - 0.02).abs() <= 1e-15);
        assert_eq!(ties[0].to_bits(), ties[1].to_bits());
        assert_eq!(ties[1].to_bits(), ties[2].to_bits());
    }

    #[test]
    fn bh_supports_n_greater_than_len() {
        // 6/2 * 0.1 = 0.3, 6/1 * 0.04 = 0.24
        let mut padded = [0.04_f64, 0.1];
        benjamini_hochberg(padded.iter_mut(), Some(6)).expect("valid p-values");
        assert!((padded[0] - 0.24).abs() <= 1e-15);
        assert!((padded[1] - 0.3).abs() <= 1e-15);
    }

    #[test]
    fn bh_f32_rounds_to_significance_threshold_once() {
        let mut p = [0.001_f32, 0.01, 0.0375, 0.2];
        benjamini_hochberg(p.iter_mut(), None).expect("valid f32");
        assert_eq!(p[2].to_bits(), 0.05_f32.to_bits());
    }

    #[test]
    fn bh_rounds_rational_scaling_once_in_f64() {
        // Rounding `7.0 / 3.0` before multiplying by `p[2]` gives the next larger f64.
        let mut p = [0.001_f64, 0.01, 0.094_732_603_048_299_67];
        benjamini_hochberg(p.iter_mut(), Some(7)).expect("valid p-values");
        assert_eq!(p[2].to_bits(), 0.221_042_740_446_032_56_f64.to_bits());
    }
}
