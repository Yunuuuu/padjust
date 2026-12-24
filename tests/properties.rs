use padjust::{Method, adjust, adjust_with_n};
use proptest::prelude::*;

fn adjusted(p: &[f64], method: Method) -> Vec<f64> {
    let mut out = p.to_vec();
    adjust(&mut out, method).expect("valid p-values");
    out
}

fn adjusted_with_n(p: &[f64], method: Method, n: usize) -> Vec<f64> {
    let mut out = p.to_vec();
    adjust_with_n(&mut out, method, n).expect("n >= non_nan_len");
    out
}

/// Independent literal implementation of R's O(n^2) `stats::p.adjust(..., "hommel")`
/// used to cross-check `padjust`'s O(n log n) Hommel implementation.
fn r_hommel_reference(p: &[f64], n: usize) -> Vec<f64> {
    let mut out = p.to_vec();
    let nna_indices: Vec<usize> = p
        .iter()
        .enumerate()
        .filter_map(|(i, x)| (!x.is_nan()).then_some(i))
        .collect();
    let lp = nna_indices.len();
    assert!(n >= lp);
    if n <= 1 || lp == 0 {
        return out;
    }
    if n == 2 {
        return adjusted_with_n(p, Method::Hochberg, n);
    }

    let mut padded: Vec<(usize, f64)> = nna_indices
        .iter()
        .enumerate()
        .map(|(pos, &orig)| (pos, p[orig]))
        .collect();
    for pos in lp..n {
        padded.push((pos, 1.0));
    }
    padded.sort_by(|a, b| a.1.total_cmp(&b.1));

    let min_ratio = padded
        .iter()
        .enumerate()
        .map(|(idx, &(_, val))| (n as f64) * val / ((idx + 1) as f64))
        .fold(f64::INFINITY, f64::min);

    let mut pa = vec![min_ratio; n];
    let mut q = vec![min_ratio; n];

    for j in (2..n).rev() {
        let jf = j as f64;
        let split = n - j + 1;
        let q1 = padded[split..n]
            .iter()
            .enumerate()
            .map(|(offset, &(_, val))| jf * val / ((offset + 2) as f64))
            .fold(f64::INFINITY, f64::min);

        for k in 0..split {
            q[k] = (jf * padded[k].1).min(q1);
        }
        let tail = q[split - 1];
        for slot in &mut q[split..n] {
            *slot = tail;
        }
        for k in 0..n {
            pa[k] = pa[k].max(q[k]);
        }
    }

    for k in 0..n {
        let (orig_pos, val) = padded[k];
        if orig_pos < lp {
            out[nna_indices[orig_pos]] = pa[k].max(val);
        }
    }
    out
}

fn unit_pvalues(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(0.0_f64..=1.0_f64, 0..=max_len)
}

fn pvalues_with_nans(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
    let elem = prop_oneof![
        8 => 0.0_f64..=1.0_f64,
        1 => (1_u64..=16_u64).prop_map(f64::from_bits), // subnormals
        1 => Just(0.0_f64),
        1 => Just(1.0_f64),
        2 => Just(f64::NAN),
    ];
    prop::collection::vec(elem, 0..=max_len)
}

proptest! {
    #[test]
    fn unit_interval_bounds_and_monotonicity(
        p in unit_pvalues(64),
        extra_n in 0_usize..=20,
    ) {
        let n = p.len() + extra_n;
        for &method in Method::ALL {
            let adj = adjusted_with_n(&p, method, n);
            prop_assert_eq!(adj.len(), p.len());

            // Bounds: p_i <= adj_i <= 1.0 for inputs in [0.0, 1.0].
            for (i, (&raw, &val)) in p.iter().zip(adj.iter()).enumerate() {
                prop_assert!(
                    val >= raw - 1e-15 && val <= 1.0,
                    "method={method} i={i} raw={raw} adj={val}"
                );
            }

            // Order preservation: p_i <= p_j => adj_i <= adj_j (up to FP eps).
            for i in 0..p.len() {
                for j in 0..p.len() {
                    if p[i] <= p[j] {
                        prop_assert!(
                            adj[i] <= adj[j] + 1e-14,
                            "method={method} p[{i}]={} <= p[{j}]={} but adj {} > {}",
                            p[i], p[j], adj[i], adj[j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inter_method_dominance_inequalities(
        p in unit_pvalues(48),
        extra_n in 0_usize..=16,
    ) {
        let n = p.len() + extra_n;
        let bonf = adjusted_with_n(&p, Method::Bonferroni, n);
        let holm = adjusted_with_n(&p, Method::Holm, n);
        let hoch = adjusted_with_n(&p, Method::Hochberg, n);
        let homm = adjusted_with_n(&p, Method::Hommel, n);
        let bh = adjusted_with_n(&p, Method::BH, n);
        let by = adjusted_with_n(&p, Method::BY, n);

        let eps = 1e-13;
        for i in 0..p.len() {
            prop_assert!(bonf[i] + eps >= holm[i], "bonf < holm at {i}");
            prop_assert!(holm[i] + eps >= hoch[i], "holm < hochberg at {i}");
            prop_assert!(hoch[i] + eps >= homm[i], "hochberg < hommel at {i}");
            prop_assert!(homm[i] + eps >= bh[i], "hommel < bh at {i}");
            prop_assert!(by[i] + eps >= bh[i], "by < bh at {i}");
        }
    }

    #[test]
    fn hommel_fast_matches_r_quadratic_reference(
        p in pvalues_with_nans(60),
        extra_n in 0_usize..=25,
    ) {
        let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
        let n = non_nan_len + extra_n;

        let got = adjusted_with_n(&p, Method::Hommel, n);
        let expected = r_hommel_reference(&p, n);

        prop_assert_eq!(got.len(), expected.len());
        for (i, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
            if w.is_nan() {
                prop_assert!(g.is_nan(), "idx {i}: expected NaN, got {g}");
            } else {
                prop_assert!(
                    (g - w).abs() <= 1e-13,
                    "idx {i} (n={n}, lp={non_nan_len}): got {g:?}, want {w:?}, diff {}",
                    (g - w).abs()
                );
            }
        }
    }

    #[test]
    fn permutation_invariance_and_default_n_equivalence(
        p in pvalues_with_nans(40),
    ) {
        let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
        let mut rev = p.clone();
        rev.reverse();

        for &method in Method::ALL {
            let fwd = adjusted(&p, method);
            let explicit = adjusted_with_n(&p, method, non_nan_len);
            let mut bwd = adjusted(&rev, method);
            bwd.reverse();

            for i in 0..p.len() {
                if p[i].is_nan() {
                    prop_assert!(fwd[i].is_nan());
                    prop_assert!(explicit[i].is_nan());
                    prop_assert!(bwd[i].is_nan());
                } else {
                    prop_assert_eq!(fwd[i].to_bits(), explicit[i].to_bits());
                    prop_assert!((fwd[i] - bwd[i]).abs() <= 1e-14);
                }
            }
        }
    }
}
