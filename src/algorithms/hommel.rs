use alloc::vec::Vec;

use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::hochberg::hochberg_impl;
use super::{
    clamp_one, fused_mul_usize, fused_scale, is_large_usize, max_non_nan, min_non_nan, upper_bound,
    usize_to_f64, usize_to_two_float,
};

pub(crate) fn hommel<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hommel_impl)
}

/// Hommel adjustment on ascending-sorted `slots` in `[0.0, 1.0]` for `n`
/// total comparisons (treating `n - slots.len()` missing values as `1.0`).
///
/// The lower convex hull keeps the ranks that can give the smallest slope.
/// See [Meijer, Krebs, & Goeman (2019)](https://doi.org/10.1002/bimj.201700316).
/// Uses `O(slots.len())` space without materializing implicit `1.0`s.
fn hommel_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // Expand the candidate search window around each hull tangent by 1 every
    // `1 / sqrt(4 * EPSILON)` ranks to cover floating-point slope rounding.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the reciprocal is an exact positive integer that fits in u64"
    )]
    const RADIUS_STEP: u64 = ((1.0 / (4.0 * f64::EPSILON)) as u64).isqrt();

    if n <= 1 || slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }
    if n == 2 {
        hochberg_impl::<T, false>(slots, n);
        return;
    }

    // If the step exceeds usize::MAX, no slice can reach the first step.
    let radius = usize::try_from(RADIUS_STEP).map_or(0, |step| (slots.len() - 1) / step);
    if is_large_usize(n) {
        hommel_with_radius::<T, true>(slots, n, radius);
    } else {
        hommel_with_radius::<T, false>(slots, n, radius);
    }
}

fn hommel_with_radius<T: Float, const LARGE: bool>(slots: &mut [&mut T], n: usize, radius: usize) {
    let lp = slots.len();
    let pad = n - lp;

    // The final candidate at rank `n` always simplifies to `p_max`
    // (`slots[lp - 1]` when `pad == 0`, or an implicit `1.0` when `pad > 0`).
    // Seeding `best` with `p_max` avoids rounding `(j * p_max) / j` and lets
    // the inner loop stop at `last_candidate` (before rank `n` and before any
    // implicit trailing `1.0`s).
    let p_max = if pad == 0 {
        (*slots[lp - 1]).into()
    } else {
        1.0
    };
    let last_candidate = lp.min(n - 1);

    // Rows in a block share the candidate interval between neighboring tangents.
    let stride = 2 * radius + 1;
    let mut next_sample = radius + 1;
    let mut caps = Vec::with_capacity(lp);
    let mut upper = lp;
    let mut tangent = lp;
    let mut record_caps = |end: usize, next: usize| {
        let lo = next.saturating_sub(radius);
        let hi = (upper + radius).min(last_candidate);
        for idx in caps.len()..end {
            // For window size `j = n - m`, find `min (j * p) / denom` over
            // candidate ranks `x`, with `p = slots[x - 1]` and `denom = x - m`.
            let m = lp - idx - 1;
            let j = n - m;
            let j_f = usize_to_f64::<LARGE>(j);
            let mut best = p_max;
            let mut bound = upper_bound(best);
            for x in lo.max(m + 1)..=hi {
                let p: f64 = (*slots[x - 1]).into();
                let denom = x - m;
                if p * j_f <= bound * usize_to_f64::<LARGE>(denom) {
                    let num = usize_to_two_float::<LARGE>(j);
                    let den = usize_to_two_float::<LARGE>(denom);
                    best = min_non_nan(best, fused_scale(p, num, den));
                    bound = upper_bound(best);
                }
            }
            caps.push(best);
        }
        (upper, tangent) = (tangent, next);
    };

    // Lower convex hull of `(x_new, y_new)` stored in decreasing `x` order
    // inside `hull[head..]`: push smaller `x` at the back, advance `head` to
    // drop dominated larger `x`.
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256));
    let mut head = 0_usize;

    for m in (0..lp).rev() {
        let x_new = m + 1;
        let y_new: f64 = (*slots[m]).into();

        // Reuse the space before `head` once only one point needs moving.
        if head >= 64 && hull.len() - head == 1 {
            hull[0] = hull[head];
            hull.truncate(1);
            head = 0;
        }

        // Cross-multiply to avoid division when checking convexity (`x_new < x_a < x_b`).
        while hull.len() - head >= 2 {
            let len = hull.len();
            let (x_a, y_a) = hull[len - 1];
            let (x_b, y_b) = hull[len - 2];
            let lhs = (y_a - y_new) * usize_to_f64::<LARGE>(x_b - x_a);
            let rhs = (y_b - y_a) * usize_to_f64::<LARGE>(x_a - x_new);
            if lhs >= rhs {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push((x_new, y_new));

        // Optimal tangent from `(m, 0)` moves monotonically toward smaller `x`.
        while hull.len() - head >= 2 {
            let (x_back, y_back) = hull[head];
            let (x_prev, y_prev) = hull[head + 1];
            let lhs = y_back * usize_to_f64::<LARGE>(x_prev - m);
            let rhs = y_prev * usize_to_f64::<LARGE>(x_back - m);
            if lhs >= rhs {
                head += 1;
            } else {
                break;
            }
        }

        // Score the preceding block between its two neighboring tangents,
        // including points that left the hull.
        if lp - m == next_sample {
            record_caps(next_sample - radius - 1, hull[head].0);
            next_sample += stride;
        }
    }
    record_caps(lp, 1);

    // Once `j * val` exceeds `cap`, that `cap` applies to this and all larger values.
    let mut suffix_start = lp;
    let mut suffix_max = 0.0_f64;
    for slot in slots.iter_mut() {
        let val: f64 = (**slot).into();
        let mut scaled = fused_mul_usize::<LARGE>(val, pad + suffix_start);
        while suffix_start > 0 {
            let cap = caps[suffix_start - 1];
            if scaled <= cap {
                break;
            }
            suffix_max = max_non_nan(suffix_max, cap);
            suffix_start -= 1;
            scaled = fused_mul_usize::<LARGE>(val, pad + suffix_start);
        }
        let adjusted = max_non_nan(scaled, suffix_max);
        **slot = T::from_f64(clamp_one(adjusted));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use proptest::prelude::*;

    use super::*;

    /// Direct O(n^2) evaluation of Hommel's (1988) closed-testing definition.
    /// Take the largest `j` p-values and multiply each by `j / r`, where `r`
    /// is its rank within that group. Store the smallest result in `jc[j]`.
    /// For each p-value `pi`, `adj` is the largest `min(j * pi, jc[j])` over
    /// group sizes `j` from 1 to `n`.
    fn hommel_definition(p: &[f64], n: usize) -> Vec<f64> {
        let lp = p.len();
        let mut sorted: Vec<(Option<usize>, f64)> = p
            .iter()
            .enumerate()
            .map(|(i, &val)| (Some(i), val))
            .collect();
        sorted.resize(n, (None, 1.0));
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut jc = vec![0.0_f64; n + 1];
        for (j, slot) in jc.iter_mut().enumerate().skip(1) {
            let jf = j as f64;
            let start = n - j;
            let mut best = sorted[n - 1].1; // r = j
            for r in 1..j {
                best = best.min(fused_scale(
                    sorted[start + r - 1].1,
                    jf.into(),
                    (r as f64).into(),
                ));
            }
            *slot = best;
        }

        let mut out = vec![0.0_f64; lp];
        for &(orig_opt, pi) in &sorted {
            if let Some(orig) = orig_opt {
                let mut adj = 0.0_f64;
                for (j, &jc_j) in jc.iter().enumerate().skip(1) {
                    adj = adj.max(((j as f64) * pi).min(jc_j));
                }
                out[orig] = adj.min(1.0);
            }
        }
        out
    }

    fn run_hommel(input: &[f64], n: usize) -> Vec<f64> {
        let mut out = input.to_vec();
        hommel(out.iter_mut(), Some(n)).expect("valid p-values");
        out
    }

    fn assert_fast_matches_definition(input: &[f64], n: usize) {
        let fast = run_hommel(input, n);
        let expected = hommel_definition(input, n);

        for (i, (&f, &e)) in fast.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                f.to_bits(),
                e.to_bits(),
                "mismatch at index {i} for input={input:?}, n={n}: fast={f:?}, def={e:?}"
            );
        }
    }

    #[test]
    fn equal_p_values_stay_at_the_threshold() {
        let p = [0.05; 3];
        assert_eq!(run_hommel(&p, p.len()), p);
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn maximum_cap_does_not_round_down() {
        let p = [0.059, 0.177, 0.177];
        assert_eq!(run_hommel(&p, p.len()), [0.177; 3]);
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn tied_cross_products_match_definition_at_threshold() {
        let p = [0.015, 0.03, 0.05 * 0.75, 0.05];
        let adjusted = run_hommel(&p, p.len());
        assert_eq!(adjusted[0].to_bits(), 0.05_f64.to_bits());
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn distinct_cross_products_match_definition_at_threshold() {
        let mut p = [1.0; 50];
        p[0] = 0.00101;
        p[1..21].fill(0.021);
        p[21..41].fill(0.041);
        let adjusted = run_hommel(&p, p.len());
        assert_eq!(adjusted[0].to_bits(), 0.05_f64.to_bits());
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn rounded_scores_match_definition_on_collinear_points() {
        // At j = 5, rank 3 alone rounds down even though it leaves the hull.
        let step = 0.011 / 5.0;
        let p = [0.0025, 2.0 * step, 3.0 * step, 4.0 * step, 5.0 * step];
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn positive_radius_blocks_match_definition() {
        let mut collinear = [1.0_f64; 50];
        collinear[0] = 0.00101;
        collinear[1..21].fill(0.021);
        collinear[21..41].fill(0.041);

        let inputs: &[(&[f64], usize)] = &[
            (&[0.04, 0.001, 0.2], 3),
            (&[0.015, 0.03, 0.05 * 0.75, 0.05], 4),
            (&[0.04, 0.001, 0.2, 0.01, 0.05], 12),
            (
                &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1],
                10,
            ),
            (
                &[
                    0.001, 0.004, 0.01, 0.015, 0.02, 0.04, 0.05, 0.08, 0.1, 0.2, 0.5,
                ],
                15,
            ),
            (&collinear, 50),
            (&collinear[..25], 40),
        ];

        for &(input, n) in inputs {
            let expected = hommel_definition(input, n);
            for radius in [1_usize, 2, 5] {
                let mut got = input.to_vec();
                let mut slots: Vec<&mut f64> = got.iter_mut().collect();
                slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
                hommel_with_radius::<_, false>(&mut slots, n, radius);

                for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "radius={radius} n={n} idx={i}: got={g:?} expected={e:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn hommel_matches_expected_values_on_unsorted_and_padded_inputs() {
        let mut unsorted = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(unsorted.iter_mut(), None).expect("valid p-values");
        for (g, w) in unsorted.iter().zip([0.08, 0.005, 0.2, 0.04, 0.1]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut padded = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        hommel(padded.iter_mut(), Some(8)).expect("valid p-values");
        for (g, w) in padded.iter().zip([0.2, 0.008, 0.8, 0.07, 0.25]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // The three largest values are 0.03 and two missing ones. Their cap
        // of 0.09 exceeds the caps for larger groups (0.06, 0.05 and 0.045).
        let mut ties = [0.03_f64; 4];
        hommel(ties.iter_mut(), Some(6)).expect("valid p-values");
        assert_eq!(ties.map(f64::to_bits), [0.09_f64.to_bits(); 4]);
    }

    #[test]
    fn hommel_matches_definition_on_subnormal_inputs() {
        assert_fast_matches_definition(
            &[
                f64::from_bits(1),
                f64::from_bits(1),
                f64::from_bits(2),
                f64::from_bits(3),
            ],
            4,
        );
        assert_fast_matches_definition(
            &[
                f64::from_bits(1),
                f64::from_bits(2),
                f64::from_bits(3),
                f64::from_bits(4),
                f64::from_bits(6),
            ],
            8,
        );
    }

    #[test]
    fn hommel_n_equals_two_delegates_to_hochberg() {
        let mut pair = [0.02_f64, 0.04];
        hommel(pair.iter_mut(), None).expect("valid p-values");
        assert!((pair[0] - 0.04).abs() <= 1e-15);
        assert!((pair[1] - 0.04).abs() <= 1e-15);

        let mut single_padded = [0.02_f64];
        hommel(single_padded.iter_mut(), Some(2)).expect("valid p-values");
        assert!((single_padded[0] - 0.04).abs() <= 1e-15);
    }

    #[test]
    fn hommel_handles_padded_inputs_past_hull() {
        // Padding pushes both values in `saturated` to 1, but only `mixed[1]` reaches 1.
        let mut saturated = [0.6_f64, 0.9];
        hommel(saturated.iter_mut(), Some(5)).expect("valid p-values");
        assert_eq!(saturated.map(f64::to_bits), [1.0_f64.to_bits(); 2]);

        let mut mixed = [0.2_f64, 0.8];
        hommel(mixed.iter_mut(), Some(4)).expect("valid p-values");
        assert!((mixed[0] - 0.8).abs() <= 1e-15);
        assert_eq!(mixed[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn hommel_handles_huge_n_in_linear_space() {
        let mut p = [1e-12_f64, 1e-10];
        hommel(p.iter_mut(), Some(1_000_000_000)).expect("valid p-values");
        assert!((p[0] - 1e-3).abs() <= 1e-12);
        assert!((p[1] - 0.099_999_999_9).abs() <= 1e-12);
    }

    #[test]
    fn hommel_clamps_only_the_value_above_one_with_padding() {
        // `4 * p[0]` and `2 * p[1]` are the f64 values immediately below and above 1.
        let below_one = 1.0 - f64::EPSILON / 2.0;
        let above_one = 1.0 + f64::EPSILON;
        let mut p = [below_one / 4.0, above_one / 2.0];
        hommel(p.iter_mut(), Some(4)).expect("valid p-values");
        assert_eq!(p.map(f64::to_bits), [below_one, 1.0].map(f64::to_bits));
    }

    #[test]
    fn hommel_compacts_hull_without_losing_exactness() {
        // Strictly convex curve of 160 points pushes `head >= 64` and triggers hull compaction.
        let input: Vec<f64> = (1..=160_usize)
            .map(|k| {
                let u = (k as f64) / 160.0;
                u * u * u
            })
            .collect();
        assert_fast_matches_definition(&input, input.len());
    }

    fn unit_and_subnormals(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        let elem = prop_oneof![
            8 => 0.0_f64..=1.0_f64,
            1 => (1_u64..=16_u64).prop_map(f64::from_bits),
            1 => Just(0.0_f64),
            1 => Just(1.0_f64),
        ];
        prop::collection::vec(elem, 1..=max_len)
    }

    proptest! {
        #[test]
        fn fast_matches_definition_prop(
            p in unit_and_subnormals(60),
            extra_n in 0_usize..=25,
        ) {
            let n = (p.len() + extra_n).max(2);
            let got = run_hommel(&p, n);
            let expected = hommel_definition(&p, n);
            prop_assert_eq!(got, expected);
        }
    }
}
