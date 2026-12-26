use crate::two_float::TwoFloat;
use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::{
    fused_scale, is_large_usize, min_non_nan, upper_bound, usize_to_f64, usize_to_two_float,
};

pub(crate) fn benjamini_hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |slots, n| {
        benjamini_hochberg_scale(slots, n.into(), 1.0);
    })
}

/// Reverse cumulative minimum of `(p * scale) / rank`, capped at `initial_min`.
/// Shared by BH (`scale = n`, `cap = 1`), BY (`scale = H_n * n`, `cap = 1`),
/// and Storey's q-value (`scale = pi0 * n`, `cap = pi0`).
pub(super) fn benjamini_hochberg_scale<T: Float>(
    slots: &mut [&mut T],
    scale: TwoFloat,
    initial_min: f64,
) {
    benjamini_hochberg_ratio::<T, true>(slots, scale, TwoFloat::ONE, initial_min);
}

/// Reverse cumulative minimum of `(p * scale) / (denom_scale * rank)`, capped at
/// `initial_min`. Keeping `denom_scale` in the denominator avoids an intermediate
/// division when `scale = w` and `denom_scale = 1 - lambda`.
pub(super) fn benjamini_hochberg_ratio<T: Float, const UNIT_DENOM: bool>(
    slots: &mut [&mut T],
    scale: TwoFloat,
    denom_scale: TwoFloat,
    initial_min: f64,
) {
    #[cold]
    fn benjamini_hochberg_ratio_large_cold<T: Float, const UNIT_DENOM: bool>(
        slots: &mut [&mut T],
        scale: TwoFloat,
        denom_scale: TwoFloat,
        initial_min: f64,
    ) {
        benjamini_hochberg_ratio_impl::<T, true, UNIT_DENOM>(
            slots,
            scale,
            denom_scale,
            initial_min,
        );
    }

    if slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }

    if is_large_usize(slots.len()) {
        benjamini_hochberg_ratio_large_cold::<T, UNIT_DENOM>(
            slots,
            scale,
            denom_scale,
            initial_min,
        );
    } else {
        benjamini_hochberg_ratio_impl::<T, false, UNIT_DENOM>(
            slots,
            scale,
            denom_scale,
            initial_min,
        );
    }
}

fn benjamini_hochberg_ratio_impl<T: Float, const LARGE: bool, const UNIT_DENOM: bool>(
    slots: &mut [&mut T],
    scale: TwoFloat,
    denom_scale: TwoFloat,
    mut running_min: f64,
) {
    let lp = slots.len();
    let mut bound = upper_bound(if UNIT_DENOM {
        running_min
    } else {
        running_min * denom_scale.hi()
    });
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let rank = lp - step;
            let p: f64 = (**slot).into();
            if p * scale.hi() <= bound * usize_to_f64::<LARGE>(rank) {
                let rank_tf = usize_to_two_float::<LARGE>(rank);
                let denom = if UNIT_DENOM {
                    rank_tf
                } else {
                    denom_scale * rank_tf
                };
                running_min = min_non_nan(running_min, fused_scale(p, scale, denom));
                bound = upper_bound(if UNIT_DENOM {
                    running_min
                } else {
                    running_min * denom_scale.hi()
                });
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
