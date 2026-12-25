use crate::two_float::TwoFloat;
use crate::{Error, Float};

use super::{apply_sorted_iter, max_non_nan, min_non_nan, scale_p, upper_bound};

pub(crate) fn two_stage_bh<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, two_stage_impl::<T, false>)
}

pub(crate) fn two_stage_bky<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, two_stage_impl::<T, true>)
}

/// Find the smallest significance level that rejects each hypothesis in
/// the sorted `slots`, capped at 1. `n` is the total number of tests.
///
/// This direct calculation for both methods assumes `slots` contains all
/// `n` p-values as `f64`, including a 1 for each missing test. It omits
/// rounding corrections so the two stages are easier to see.
///
/// `stage_alpha` computes the `alpha` needed for `p` to pass at `rank`,
/// capped at 1. BH tests at `alpha` and BKY tests at `alpha / (1 + alpha)`.
/// For BKY, the result reaches 1 at `weighted == rank / 2`.
///
/// ```rust
/// fn two_stage_impl<const BKY: bool>(slots: &mut [&mut f64]) {
///     let n = slots.len();
///     let stage_alpha = |p: f64, count: f64, rank: f64| {
///         let weighted = p * count;
///         if !BKY {
///             (weighted / rank).min(1.0) // TwoStageBH
///         } else if weighted >= rank / 2.0 {
///             1.0
///         } else {
///             weighted / (rank - weighted) // TwoStageBKY
///         }
///     };
///
///     let mut min_level = 1.0_f64;
///     for i in (0..slots.len()).rev() {
///         let p = *slots[i];
///         let rank = (i + 1) as f64;
///
///         for first_rank in 0..=i {
///             // Stage one must reject at least `first_rank` hypotheses.
///             let first = if first_rank == 0 {
///                 0.0
///             } else {
///                 let first_p = *slots[first_rank - 1];
///                 stage_alpha(first_p, n as f64, first_rank as f64)
///             };
///
///             // Stage two uses the remaining count to reach `rank`.
///             let second = stage_alpha(p, (n - first_rank) as f64, rank);
///
///             // Both stages must pass. Keep the lowest level that works.
///             let required = first.max(second);
///             min_level = min_level.min(required);
///         }
///         *slots[i] = min_level;
///     }
/// }
///
/// let mut bh = [0.01, 0.03, 0.06, 0.20];
/// let mut bky = bh;
/// two_stage_impl::<false>(&mut bh.each_mut());
/// // bh = [0.04, 0.045, 0.06, 0.08]
/// two_stage_impl::<true>(&mut bky.each_mut());
/// // bky ≈ [0.041667, 0.047120, 0.063830, 0.086957]
/// # assert_eq!(bh, [0.04, 0.045, 0.06, 0.08]);
/// # for (level, got) in bh.into_iter().zip(bky) {
/// #     assert!((got - level / (1.0 - level)).abs() <= f64::EPSILON);
/// # }
/// ```
///
/// The optimized loop below only moves `first_rank` toward zero, reducing
/// the scan from `O(n²)` to `O(n)`.
fn two_stage_impl<T: Float, const BKY: bool>(slots: &mut [&mut T], n: usize) {
    let nf = n as f64;

    // Rejecting a larger p-value also rejects every smaller one. Walk
    // backwards so `slots[i]` can reuse `min_level` from later slots.
    let mut min_level = 1.0;
    let (mut lo_bound, mut hi_bound) = ratio_bounds::<BKY>(min_level);
    let mut first_rank = slots.len();
    for i in (0..slots.len()).rev() {
        let p: f64 = (*slots[i]).into();
        let rank = (i + 1) as f64;
        // Among implicit trailing ones, rank n gives the smallest ratio (1 / n).
        // Use it when p / rank >= 1 / n, breaking rounded ties with the product error.
        let (p, rank) = if n > slots.len() && TwoFloat::new_mul(p, nf) >= rank {
            (1.0, nf)
        } else {
            (p, rank)
        };

        // Rejecting `i + 1` hypotheses in stage one already covers `slots[i]`.
        // Keeping `first_rank <= i` also ensures `first_p` reads an original p-value.
        first_rank = first_rank.min(i);
        let mut count = (n - first_rank) as f64;
        while p * count <= hi_bound * rank {
            // Fast-skip steps guaranteed to have `second < min_level <= first`.
            while first_rank > 0 && p * count < lo_bound * rank {
                let first_p: f64 = (*slots[first_rank - 1]).into();
                if first_p * nf <= hi_bound * (first_rank as f64) {
                    break;
                }
                first_rank -= 1;
                count = (n - first_rank) as f64;
            }
            if p * count > hi_bound * rank {
                break;
            }
            let second = stage_alpha::<BKY>(p, count, rank);
            if first_rank == 0 || second >= min_level {
                min_level = min_non_nan(min_level, second);
                (lo_bound, hi_bound) = ratio_bounds::<BKY>(min_level);
                break;
            }
            let first_p: f64 = (*slots[first_rank - 1]).into();
            let first_rank_f = first_rank as f64;
            if first_p * nf <= hi_bound * first_rank_f {
                let first = stage_alpha::<BKY>(first_p, nf, first_rank_f);
                if first <= second {
                    min_level = min_non_nan(min_level, second);
                    (lo_bound, hi_bound) = ratio_bounds::<BKY>(min_level);
                    break;
                }
                // Here `first > second`. Once we record `first`, this `first_rank`
                // cannot improve any earlier slot because `first` stays the same.
                min_level = min_non_nan(min_level, first);
                (lo_bound, hi_bound) = ratio_bounds::<BKY>(min_level);
            }
            first_rank -= 1;
            count = (n - first_rank) as f64;
        }
        *slots[i] = T::from_f64(min_level);
    }
}

/// Returns `(lo_bound, hi_bound)` bracketing the `p * count / rank` threshold
/// corresponding to `level` so cheap `f64` product checks can safely skip
/// exact `TwoFloat` evaluation.
#[inline]
fn ratio_bounds<const BKY: bool>(level: f64) -> (f64, f64) {
    let ratio = if BKY { level / (1.0 + level) } else { level };
    let lo = max_non_nan(ratio * (1.0 - 4.0 * f64::EPSILON) - f64::from_bits(2), 0.0);
    (lo, upper_bound(ratio))
}

/// Evaluates the stage cutoff `alpha` for `(p, count, rank)`.
///
/// For `BKY`, values where `p * count >= rank / 2` cap at `1.0` so the
/// denominator `rank - p * count` stays positive; for `BH`, callers clamp
/// against `min_level <= 1.0`.
#[inline]
fn stage_alpha<const BKY: bool>(p: f64, count: f64, rank: f64) -> f64 {
    let denominator = if BKY {
        let weighted = TwoFloat::new_mul(p, count);
        let rem = rank - weighted;
        if weighted >= rem {
            return 1.0;
        }
        rem
    } else {
        rank.into()
    };
    scale_p(p, count.into(), denominator)
}

#[cfg(test)]
mod tests {
    use super::{two_stage_bh, two_stage_bky};

    #[test]
    fn two_stage_returns_the_smallest_alpha_that_rejects_each_hypothesis() {
        let mut bh = [0.01_f64, 0.4];
        let mut bky = bh;
        two_stage_bh(bh.iter_mut(), None).expect("valid");
        two_stage_bky(bky.iter_mut(), None).expect("valid");

        for (got, want) in bh.into_iter().zip([0.02, 0.2]) {
            assert!((got - want).abs() <= 1e-15, "BH got {got}, want {want}");
        }
        for (got, want) in bky.into_iter().zip([1.0 / 49.0, 0.25]) {
            assert!((got - want).abs() <= 1e-15, "BKY got {got}, want {want}");
        }
    }

    #[test]
    fn two_stage_bh_handles_tied_bh_values_and_first_stage_jumps() {
        let mut p = [0.031_25_f64, 0.093_75, 0.140_625, 0.625];
        two_stage_bh(p.iter_mut(), None).expect("valid");
        let expected = [0.125, 0.140_625, 0.140_625, 0.187_5];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_bky_rejects_all_four_at_exactly_one_half() {
        let mut p = [0.25_f64, 0.25, 0.25, 1.0];
        two_stage_bky(p.iter_mut(), None).expect("valid");
        assert_eq!(p.map(f64::to_bits), [0.5_f64.to_bits(); 4]);
    }

    #[test]
    fn two_stage_treats_missing_comparisons_as_ones() {
        let mut bh = [0.015_625_f64, 0.062_5, 1.0];
        let mut bh_padded = [0.015_625_f64, 0.062_5, 1.0, 1.0];
        let mut bky = bh;
        let mut bky_padded = bh_padded;

        two_stage_bh(bh.iter_mut(), Some(4)).expect("valid");
        two_stage_bh(bh_padded.iter_mut(), None).expect("valid");
        assert_eq!(bh.map(f64::to_bits), bh_padded.map(f64::to_bits)[..3]);

        two_stage_bky(bky.iter_mut(), Some(4)).expect("valid");
        two_stage_bky(bky_padded.iter_mut(), None).expect("valid");
        assert_eq!(bky.map(f64::to_bits), bky_padded.map(f64::to_bits)[..3]);
    }

    #[test]
    fn two_stage_bky_caps_values_at_one() {
        let mut p = [0.0_f64, 0.125, 1.0, 1.0, 1.0];
        two_stage_bky(p.iter_mut(), None).expect("valid");
        let expected = [0.0, 1.0 / 3.0, 1.0, 1.0, 1.0];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_preserves_f64_precision_for_tied_values() {
        let mut bh = [0.003_f64; 3];
        let mut bky = [0.04_f64; 3];
        two_stage_bh(bh.iter_mut(), Some(6)).expect("valid");
        two_stage_bky(bky.iter_mut(), Some(7)).expect("valid");

        assert_eq!(bh.map(f64::to_bits), [0.006_f64.to_bits(); 3]);
        assert_eq!(
            bky.map(f64::to_bits),
            [0.102_941_176_470_588_24_f64.to_bits(); 3]
        );
    }

    #[test]
    fn two_stage_f32_rounds_only_after_final_scaling() {
        let mut bh = [0.001_f32, 0.012];
        let mut bky = bh;
        two_stage_bh(bh.iter_mut(), Some(6)).expect("valid");
        two_stage_bky(bky.iter_mut(), Some(6)).expect("valid");

        assert_eq!(bh[1].to_bits(), 0.030_000_001_f32.to_bits());
        assert_eq!(bky[1].to_bits(), 0.030_927_835_f32.to_bits());
    }

    #[test]
    fn two_stage_padded_check_distinguishes_product_just_below_rank() {
        // Exact `0.3_f64 * 10 < 3` even though `0.3 * 10.0` rounds up to `3.0`.
        // One first-stage rejection leaves 9 tests, so `p[2] * 9 / 3` rounds to 0.8999999999999999.
        let mut p = [0.001_f64, 0.2, 0.3];
        two_stage_bh(p.iter_mut(), Some(10)).expect("valid");
        assert_eq!(p[2].to_bits(), 0.899_999_999_999_999_9_f64.to_bits());
    }

    #[test]
    fn two_stage_bky_keeps_the_correction_near_min_positive() {
        // Without lifting `tiny` into normal range, `TwoFloat::new_mul(tiny, 5.0)`
        // underflows its low part even though `(5 * tiny) / (2 - 5 * tiny)` is normal.
        let tiny = f64::from_bits(0x001f_ffff_ffff_ffff);
        let mut p = [tiny, tiny, 0.9, 0.9, 0.9];
        two_stage_bky(p.iter_mut(), None).expect("valid");
        assert_eq!(p[1].to_bits(), 0x0033_ffff_ffff_ffff);
    }
}
