use alloc::collections::VecDeque;
use alloc::vec;

use super::{IndexedPValue, collect_non_nan};

/// Hommel adjustment for `n >= 2`, `non_nan_len >= 1`, and validated p-values
/// in `[0.0, 1.0]`.
///
/// Mirrors R's `stats::p.adjust`: when `n == 2`, delegates directly to
/// Hochberg's procedure. For `n >= 3`, uses the exact Meijer–Krebs–Goeman
/// (2019) algorithm in O(lp log lp) time and O(lp) space (even when `n > lp`,
/// without materializing the `n - lp` implicit trailing ones).
pub(crate) fn hommel(p: &mut [f64], n: usize, non_nan_len: usize) {
    if n == 2 {
        super::hochberg(p, n, non_nan_len);
        return;
    }

    let mut entries = collect_non_nan(p, non_nan_len);
    hommel_fast(p, &mut entries, n);
}

/// Exact O(lp log lp) Meijer–Krebs–Goeman (2019) Hommel algorithm for inputs
/// in `[0.0, 1.0]`.
///
/// Let `p_1 <= ... <= p_lp <= p_{lp+1} = 1 <= ... <= p_n = 1` (1-indexed).
/// R's Hommel adjusted p-values satisfy the exact identity:
///
/// ```text
/// adj_i = max_{j = 1..=n} (j * min(p_i, c_j))
/// ```
///
/// where `c_j = min_{k = n - j + 1 ..= n} (p_k / (k - (n - j)))`.
///
/// Letting `m = n - j`, `c_{n - m}` is the minimum slope from `(m, 0)` to the
/// points `(k, p_k)` for `k > m`, which we compute across all `m = lp - 1`
/// down to `0` in O(lp) time using a monotone lower-convex-hull deque.
/// For `j <= n - lp`, all contributing points have `p_k = 1.0`, so `c_j = 1/j`
/// and `max_{j = 1..=(n - lp)} (j * min(p_i, 1/j)) = min((n - lp) * p_i, 1.0)`.
fn hommel_fast(p: &mut [f64], entries: &mut [IndexedPValue], n: usize) {
    let lp = entries.len();
    entries.sort_by(|a, b| a.value.total_cmp(&b.value));

    let pad = n - lp;

    // `opt_high[idx]` stores the optimal hull vertex `(y_opt, denom)` for
    // `j = pad + 1 + idx` (so `idx in 0..lp`, `m = n - j = lp - 1 - idx`,
    // `denom = x_opt - m`). Keeping the numerator and denominator un-divided
    // avoids subnormal underflow and lets us evaluate `(j * y_opt) / denom`
    // in the same order as R.
    let mut opt_high = vec![(0.0_f64, 1_usize); lp];
    let mut hull: VecDeque<(usize, f64)> = VecDeque::with_capacity(lp + usize::from(pad > 0));

    if pad > 0 {
        // Among `(lp + 1, 1.0), ..., (n, 1.0)`, only `(n, 1.0)` can minimize
        // slope from any `(m, 0)` with `m < lp`.
        hull.push_back((n, 1.0));
    }

    for (idx, opt_slot) in opt_high.iter_mut().enumerate() {
        let m = lp - 1 - idx; // m goes from lp - 1 down to 0
        let x_new = m + 1; // 1-based rank of entries[m]
        let y_new = entries[m].value;

        // Maintain lower convex hull at the front: pop `a` if `a` lies on or
        // above the segment from `(x_new, y_new)` to `b`.
        while hull.len() >= 2 {
            let (x_a, y_a) = hull[0];
            let (x_b, y_b) = hull[1];
            let lhs = (y_a - y_new) * ((x_b - x_a) as f64);
            let rhs = (y_b - y_a) * ((x_a - x_new) as f64);
            if lhs >= rhs {
                hull.pop_front();
            } else {
                break;
            }
        }
        hull.push_front((x_new, y_new));

        // Optimal tangent from `(m, 0)` moves monotonically left as `m`
        // decreases; pop dominated hull vertices from the back.
        while hull.len() >= 2 {
            let len = hull.len();
            let (x_prev, y_prev) = hull[len - 2];
            let (x_back, y_back) = hull[len - 1];
            let lhs = y_back * ((x_prev - m) as f64);
            let rhs = y_prev * ((x_back - m) as f64);
            if lhs >= rhs {
                hull.pop_back();
            } else {
                break;
            }
        }

        let (x_opt, y_opt) = hull[hull.len() - 1];
        *opt_slot = (y_opt, x_opt - m);
    }

    // `suffix_max[idx] = max_{t = idx..lp} (((pad + 1 + t) * y_opt) / denom)`,
    // with sentinel `suffix_max[lp] = 0.0`.
    let mut suffix_max = vec![0.0_f64; lp + 1];
    for idx in (0..lp).rev() {
        let j = (pad + 1 + idx) as f64;
        let (y_opt, denom) = opt_high[idx];
        let jc = (j * y_opt) / (denom as f64);
        suffix_max[idx] = suffix_max[idx + 1].max(jc);
    }

    // Two-pointer sweep: as `p_i` increases, the largest `idx` with
    // `y_opt / denom >= p_i` (equivalently `y_opt >= p_i * denom`) decreases
    // monotonically.
    let mut ptr = lp; // `ptr` is one past the candidate `idx` (`ptr == 0` means none)
    let pad_f = pad as f64;
    for entry in entries.iter() {
        let val = entry.value;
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
            (j_star * val).max(suffix_max[ptr])
        } else {
            // `val > c_{pad + 1}`; combine best from `j <= pad` and `j > pad`.
            let low_best = (pad_f * val).min(1.0);
            low_best.max(suffix_max[0])
        };

        // Mathematically bounded by 1.0 for inputs in [0.0, 1.0]; guard against
        // 1-ULP overshoot.
        p[entry.index] = adjusted.min(1.0);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    /// Literal R `stats::p.adjust(..., method = "hommel")` recurrence used to
    /// cross-check `hommel_fast`.
    fn hommel_r_exact(p: &mut [f64], entries: &[IndexedPValue], n: usize) {
        let lp = entries.len();
        let mut padded: Vec<(usize, f64)> = Vec::with_capacity(n);
        for (pos, entry) in entries.iter().enumerate() {
            padded.push((pos, entry.value));
        }
        for pos in lp..n {
            padded.push((pos, 1.0));
        }

        // Stable ascending sort matches R's `order(p)`.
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
            let split = n - j + 1; // R: ij <- 1:(n-j+1), i2 <- (n-j+2):n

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
                p[entries[orig_pos].index] = pa[k].max(val);
            }
        }
    }

    fn assert_fast_matches_exact(input: &[f64], n: usize) {
        let mut fast = input.to_vec();
        let mut fast_entries = collect_non_nan(&fast, fast.len());
        hommel_fast(&mut fast, &mut fast_entries, n);

        let mut exact = input.to_vec();
        let exact_entries = collect_non_nan(&exact, exact.len());
        hommel_r_exact(&mut exact, &exact_entries, n);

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
