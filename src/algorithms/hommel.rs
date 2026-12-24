use alloc::vec::Vec;

use crate::{Error, Float};

use super::hochberg::hochberg_impl;
use super::{apply_sorted_iter, clamp_one, max_non_nan, min_non_nan};

pub(crate) fn hommel<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hommel_impl)
}

/// Hommel adjustment on ascending-sorted slots in `[0.0, 1.0]`.
///
/// The hull of Meijer, Krebs, & Goeman (2019) locates the candidates for
/// `cap_j = min_{r=1..j} (j * p_(n-j+r)) / r`. Each output is the maximum
/// of `min(j * p_i, cap_j)` over all j. The sweep uses O(lp) space without
/// materializing implicit ones.
fn hommel_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // Increase the search radius by one every 1 / sqrt(4ε) ranks.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the reciprocal is an exact positive integer and its square root fits in 32 bits"
    )]
    const RADIUS_STEP: usize = ((1.0 / (4.0 * f64::EPSILON)) as u64).isqrt() as usize;

    if n <= 1 {
        return;
    }
    if n == 2 {
        hochberg_impl(slots, n);
        return;
    }

    let radius = (slots.len() - 1) / RADIUS_STEP;
    hommel_with_radius(slots, n, radius);
}

fn hommel_with_radius<T: Float>(slots: &mut [&mut T], n: usize, radius: usize) {
    let lp = slots.len();
    let pad = n - lp;

    // Revisit near-ties in R's arithmetic order. Rows in a block share
    // the candidate interval between the two neighboring tangents.
    let stride = 2 * radius + 1;
    let mut next_sample = radius + 1;
    let mut caps = Vec::with_capacity(lp);
    let mut upper = lp;
    let mut tangent = lp;
    let mut record_caps = |end: usize, next: usize| {
        let lo = next.saturating_sub(radius);
        let hi = (upper + radius).min(lp);
        for idx in caps.len()..end {
            let m = lp - idx - 1;
            let j = (n - m) as f64;
            // The implicit ones contribute a minimum of 1.
            let mut best = 1.0;
            for x in lo.max(m + 1)..=hi {
                let p: f64 = (*slots[x - 1]).into();
                best = min_non_nan(best, (j * p) / (x - m) as f64);
            }
            caps.push(best);
        }
        (upper, tangent) = (tangent, next);
    };

    // Lower convex hull of `(k, p_k)` stored in decreasing `x` order inside
    // `hull[head..]`: push smaller `x` at the back, advance `head` to drop
    // dominated larger `x`.
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256));
    let mut head = 0_usize;

    for m in (0..lp).rev() {
        let x_new = m + 1;
        let y_new: f64 = (*slots[m]).into();

        // Compact once the active hull shrinks to one vertex to stay L1-hot.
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
            let lhs = (y_a - y_new) * (x_b - x_a) as f64;
            let rhs = (y_b - y_a) * (x_a - x_new) as f64;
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
            let lhs = y_back * (x_prev - m) as f64;
            let rhs = y_prev * (x_back - m) as f64;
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

    // Once j * val exceeds cap_j, the cap applies to all later values.
    let mut suffix_start = lp;
    let mut suffix_max = 0.0_f64;
    for slot in slots.iter_mut() {
        let val: f64 = (**slot).into();
        while suffix_start > 0 {
            let cap = caps[suffix_start - 1];
            let j = (pad + suffix_start) as f64;
            if j * val <= cap {
                break;
            }
            suffix_max = max_non_nan(suffix_max, cap);
            suffix_start -= 1;
        }
        let adjusted = max_non_nan((pad + suffix_start) as f64 * val, suffix_max);
        **slot = T::from_f64(clamp_one(adjusted));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use proptest::prelude::*;

    use super::*;

    /// Direct O(n^2) evaluation of Hommel's (1988) closed-testing definition:
    /// `adj_(i) = max_{j=1..=n} min(j * p_(i), min_{r=1..=j} (j * p_(n-j+r) / r))`.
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
            let mut best = f64::INFINITY;
            for r in 1..=j {
                best = best.min((jf * sorted[start + r - 1].1) / (r as f64));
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
        let mut slots: Vec<&mut f64> = out.iter_mut().collect();
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
        hommel_impl(&mut slots, n);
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
    fn tied_cross_products_match_r_at_threshold() {
        let p = [0.015, 0.03, 0.05 * 0.75, 0.05];
        let adjusted = run_hommel(&p, p.len());
        assert_eq!(adjusted[0].to_bits(), 0.05_f64.to_bits());
        assert_fast_matches_definition(&p, p.len());
    }

    #[test]
    fn distinct_cross_products_match_r_at_threshold() {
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

        // At j = 3, the cap rounds below j * p[0] despite p[2] == 3 * p[0].
        assert_fast_matches_definition(&[0.059, 0.177, 0.177], 3);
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
                hommel_with_radius(&mut slots, n, radius);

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
    fn fast_matches_definition_on_unit_and_subnormal_cases() {
        assert_fast_matches_definition(&[0.04, 0.001, 0.2, 0.01, 0.05], 5);
        assert_fast_matches_definition(&[0.04, 0.001, 0.2, 0.01, 0.05], 12);
        assert_fast_matches_definition(&[0.2], 5);
        assert_fast_matches_definition(&[0.0, 0.0, 0.5, 1.0], 4);
        assert_fast_matches_definition(&[0.03, 0.03, 0.03, 0.03], 6);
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
    fn n_equals_two_delegates_to_hochberg_and_pad_branch_matches() {
        assert_fast_matches_definition(&[0.02, 0.04], 2);
        assert_fast_matches_definition(&[0.02], 2);
        assert_fast_matches_definition(&[0.6, 0.9], 5);
        assert_fast_matches_definition(&[0.2, 0.8], 4);
    }

    #[test]
    fn huge_n_and_overshoot_guard_and_hull_compaction() {
        // n = 1_000_000_000 with lp = 2 must run in O(lp) time and space.
        let got = run_hommel(&[1e-12, 1e-10], 1_000_000_000);
        assert!((got[0] - 1e-3).abs() <= 1e-12);
        assert!((got[1] - 0.099_999_999_9).abs() <= 1e-12);

        // Denominators where `(j * (1.0 / j))` can round above 1.0 without guard.
        for size in [7_usize, 29, 41, 49, 55] {
            let mut ones = vec![1.0_f64; size];
            ones[0] = 1.0 / (size as f64);
            for val in run_hommel(&ones, size) {
                assert!((0.0..=1.0).contains(&val), "size={size} val={val:?}");
            }
        }

        // Large skewed input exercises hull compaction (`head >= 64`).
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut input = Vec::with_capacity(2000);
        for _ in 0..2000_usize {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let u = ((bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            input.push(u * u * u);
        }
        let adj = run_hommel(&input, input.len());
        for (&raw, &val) in input.iter().zip(&adj) {
            assert!((raw..=1.0).contains(&val), "raw={raw:?} val={val:?}");
        }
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

        #[test]
        fn n_equals_two_matches_hochberg_prop(
            a in 0.0_f64..=1.0_f64,
            b in 0.0_f64..=1.0_f64,
        ) {
            let mut homm = [a, b];
            let mut h_slots: Vec<&mut f64> = homm.iter_mut().collect();
            h_slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
            hommel_impl(&mut h_slots, 2);

            let mut hoch = [a, b];
            let mut c_slots: Vec<&mut f64> = hoch.iter_mut().collect();
            c_slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
            hochberg_impl(&mut c_slots, 2);

            prop_assert_eq!(homm[0].to_bits(), hoch[0].to_bits());
            prop_assert_eq!(homm[1].to_bits(), hoch[1].to_bits());
        }
    }
}
