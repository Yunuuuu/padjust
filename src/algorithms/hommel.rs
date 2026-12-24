use alloc::vec;
use alloc::vec::Vec;

use crate::{Error, Float};

use super::hochberg::hochberg_impl;
use super::{apply_sorted_iter, clamp_one, max_non_nan};

pub(crate) fn hommel<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, hommel_impl)
}

/// Exact Hommel adjustment on ascending-sorted slots in `[0.0, 1.0]` (`n >= 2`).
///
/// Matches R's `stats::p.adjust`: delegates to Hochberg when `n == 2`, and for
/// `n >= 3` computes `adj_i = max_{j=1..=n} (j * min(p_i, c_j))` in O(lp) time
/// and space via Meijer, Krebs, & Goeman (2019), handling `n > lp` without
/// materializing the `n - lp` implicit trailing ones.
fn hommel_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    if n <= 1 {
        return;
    }
    if n == 2 {
        hochberg_impl(slots, n);
        return;
    }

    let lp = slots.len();
    let pad = n - lp;

    // Store `(y_opt, denom)` un-divided for `j = pad + 1 + idx` so we can
    // evaluate `(j * y_opt) / denom` in R's order without subnormal underflow.
    let mut opt_high: Vec<(T, usize)> = Vec::with_capacity(lp);

    // Lower convex hull of `(k, p_k)` stored in decreasing `x` order inside
    // `hull[head..]`: push smaller `x` at the back, advance `head` to drop
    // dominated larger `x`.
    let mut hull: Vec<(usize, T)> = Vec::with_capacity(lp.min(256) + 2);
    let mut head = 0_usize;

    if pad > 0 {
        // Among implicit trailing `(lp + 1, 1.0)..=(n, 1.0)`, only `(n, 1.0)`
        // can minimize slope from `(m, 0)` for `m < lp`.
        hull.push((n, T::ONE));
    }

    for idx in 0..lp {
        let m = lp - 1 - idx;
        let x_new = m + 1;
        let y_new = *slots[m];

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
            let lhs = (y_a - y_new) * T::from_usize(x_b - x_a);
            let rhs = (y_b - y_a) * T::from_usize(x_a - x_new);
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
            let lhs = y_back * T::from_usize(x_prev - m);
            let rhs = y_prev * T::from_usize(x_back - m);
            if lhs >= rhs {
                head += 1;
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[head];
        opt_high.push((y_opt, x_opt - m));
    }

    let mut suffix_max = vec![T::ZERO; lp + 1];
    let mut running_suffix = T::ZERO;
    for idx in (0..lp).rev() {
        let j = T::from_usize(pad + 1 + idx);
        let (y_opt, denom) = opt_high[idx];
        let jc = (j * y_opt) / T::from_usize(denom);
        running_suffix = max_non_nan(running_suffix, jc);
        suffix_max[idx] = running_suffix;
    }

    // Two-pointer sweep: `c_j` is non-increasing, so the split `y_opt >= val * denom`
    // moves monotonically left as `val` increases.
    let mut ptr = lp;
    let pad_f = T::from_usize(pad);
    for slot in slots.iter_mut() {
        let val = **slot;
        while ptr > 0 {
            let (y_opt, denom) = opt_high[ptr - 1];
            if y_opt < val * T::from_usize(denom) {
                ptr -= 1;
            } else {
                break;
            }
        }

        let adjusted = if ptr > 0 {
            let j_star = T::from_usize(pad + ptr);
            max_non_nan(j_star * val, suffix_max[ptr])
        } else {
            // For `j <= pad`, `c_j = 1/j` gives closed-form max `min(pad * val, 1.0)`.
            max_non_nan(clamp_one(pad_f * val), suffix_max[0])
        };

        // Guard against 1-ULP overshoot above 1.0.
        **slot = clamp_one(adjusted);
    }
}

#[cfg(test)]
mod tests {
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
        // Triggers `ptr == 0` branch (`val > c_{pad + 1}`).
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
            for (i, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
                prop_assert!(
                    (g - w).abs() <= 1e-13,
                    "idx {i} (n={n}, lp={}): got {g:?}, want {w:?}, diff {}",
                    p.len(),
                    (g - w).abs()
                );
            }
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
