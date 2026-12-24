use alloc::vec;
use alloc::vec::Vec;

use super::{clamp_one, max_non_nan};

/// Exact Hommel adjustment on ascending-sorted slots in `[0.0, 1.0]` (`n >= 2`).
///
/// Matches R's `stats::p.adjust`: delegates to Hochberg when `n == 2`, and for
/// `n >= 3` computes `adj_i = max_{j=1..=n} (j * min(p_i, c_j))` in O(lp) time
/// and space via Meijer, Krebs, & Goeman (2019), handling `n > lp` without
/// materializing the `n - lp` implicit trailing ones.
pub(crate) fn hommel(slots: &mut [&mut f64], n: usize) {
    if n == 2 {
        super::hochberg(slots, n);
        return;
    }

    let lp = slots.len();
    let pad = n - lp;

    // Store `(y_opt, denom)` un-divided for `j = pad + 1 + idx` so we can
    // evaluate `(j * y_opt) / denom` in R's order without subnormal underflow.
    let mut opt_high: Vec<(f64, usize)> = Vec::with_capacity(lp);

    // Lower convex hull of `(k, p_k)` stored in decreasing `x` order inside
    // `hull[head..]`: push smaller `x` at the back, advance `head` to drop
    // dominated larger `x`.
    let mut hull: Vec<(usize, f64)> = Vec::with_capacity(lp.min(256) + 2);
    let mut head = 0_usize;

    if pad > 0 {
        // Among implicit trailing `(lp + 1, 1.0)..=(n, 1.0)`, only `(n, 1.0)`
        // can minimize slope from `(m, 0)` for `m < lp`.
        hull.push((n, 1.0));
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
            let lhs = (y_a - y_new) * ((x_b - x_a) as f64);
            let rhs = (y_b - y_a) * ((x_a - x_new) as f64);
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
            let lhs = y_back * ((x_prev - m) as f64);
            let rhs = y_prev * ((x_back - m) as f64);
            if lhs >= rhs {
                head += 1;
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[head];
        opt_high.push((y_opt, x_opt - m));
    }

    let mut suffix_max = vec![0.0_f64; lp + 1];
    let mut running_suffix = 0.0_f64;
    for idx in (0..lp).rev() {
        let j = (pad + 1 + idx) as f64;
        let (y_opt, denom) = opt_high[idx];
        let jc = (j * y_opt) / (denom as f64);
        running_suffix = max_non_nan(running_suffix, jc);
        suffix_max[idx] = running_suffix;
    }

    // Two-pointer sweep: `c_j` is non-increasing, so the split `y_opt >= val * denom`
    // moves monotonically left as `val` increases.
    let mut ptr = lp;
    let pad_f = pad as f64;
    for slot in slots.iter_mut() {
        let val = **slot;
        while ptr > 0 {
            let (y_opt, denom) = opt_high[ptr - 1];
            if y_opt < val * (denom as f64) {
                ptr -= 1;
            } else {
                break;
            }
        }

        let adjusted = if ptr > 0 {
            let j_star = (pad + ptr) as f64;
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
    use super::*;

    /// Literal R `stats::p.adjust(..., method = "hommel")` recurrence for cross-checking.
    fn hommel_r_exact(p: &mut [f64], n: usize) {
        let lp = p.len();
        let mut padded: Vec<(usize, f64)> = Vec::with_capacity(n);
        for (pos, &val) in p.iter().enumerate() {
            padded.push((pos, val));
        }
        for pos in lp..n {
            padded.push((pos, 1.0));
        }

        padded.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut min_ratio = f64::INFINITY;
        for (idx, &(_, val)) in padded.iter().enumerate() {
            let ratio = (n as f64) * val / ((idx + 1) as f64);
            min_ratio = if idx == 0 {
                ratio
            } else {
                min_ratio.min(ratio)
            };
        }

        let mut pa = vec![min_ratio; n];
        let mut q = vec![min_ratio; n];

        for j in (2..n).rev() {
            let jf = j as f64;
            let split = n - j + 1;

            let mut q1 = f64::INFINITY;
            for (offset, &(_, val)) in padded[split..n].iter().enumerate() {
                let denom = (offset + 2) as f64;
                let cand = jf * val / denom;
                q1 = if offset == 0 { cand } else { q1.min(cand) };
            }

            for k in 0..split {
                q[k] = (jf * padded[k].1).min(q1);
            }
            let tail_val = q[split - 1];
            for slot in &mut q[split..n] {
                *slot = tail_val;
            }

            for k in 0..n {
                pa[k] = pa[k].max(q[k]);
            }
        }

        for k in 0..n {
            let (orig_pos, val) = padded[k];
            if orig_pos < lp {
                p[orig_pos] = pa[k].max(val);
            }
        }
    }

    fn assert_fast_matches_exact(input: &[f64], n: usize) {
        let mut fast = input.to_vec();
        let mut slots: Vec<&mut f64> = fast.iter_mut().collect();
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
        hommel(&mut slots, n);

        let mut exact = input.to_vec();
        hommel_r_exact(&mut exact, n);

        for (i, (&f, &e)) in fast.iter().zip(exact.iter()).enumerate() {
            assert_eq!(
                f.to_bits(),
                e.to_bits(),
                "mismatch at index {i} for input={input:?}, n={n}: fast={f:?}, exact={e:?}"
            );
        }
    }

    #[test]
    fn fast_matches_r_exact_on_unit_and_subnormal_cases() {
        assert_fast_matches_exact(&[0.04, 0.001, 0.2, 0.01, 0.05], 5);
        assert_fast_matches_exact(&[0.04, 0.001, 0.2, 0.01, 0.05], 12);
        assert_fast_matches_exact(&[0.2], 5);
        assert_fast_matches_exact(&[0.0, 0.0, 0.5, 1.0], 4);
        assert_fast_matches_exact(&[0.03, 0.03, 0.03, 0.03], 6);
        assert_fast_matches_exact(
            &[
                f64::from_bits(1),
                f64::from_bits(1),
                f64::from_bits(2),
                f64::from_bits(3),
            ],
            4,
        );
        assert_fast_matches_exact(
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
}
