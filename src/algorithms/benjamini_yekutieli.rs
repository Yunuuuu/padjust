use super::{collect_non_nan, sort_descending_stable};

pub(crate) fn benjamini_yekutieli(p: &mut [f64], n: usize, non_nan_len: usize) {
    let mut entries = collect_non_nan(p, non_nan_len);
    sort_descending_stable(&mut entries);

    // R: q <- sum(1L / (1L:n)), which accumulates in extended precision on
    // x86_64. Fast2Sum (valid since `sum >= 1.0 > term` for all k >= 2)
    // preserves full `f64` accuracy.
    let mut sum = 1.0_f64;
    let mut comp = 0.0_f64;
    for k in 2..=n {
        let term = 1.0 / (k as f64);
        let next = sum + term;
        comp += (sum - next) + term;
        sum = next;
    }
    let harmonic = sum + comp;

    let qn = harmonic * (n as f64);
    let mut running_min = f64::INFINITY;
    for (step, entry) in entries.iter().enumerate() {
        // R: i <- lp:1L; q * n / i * p[o]
        let rank = (non_nan_len - step) as f64;
        let scaled = (qn / rank) * entry.value;
        running_min = if step == 0 {
            scaled
        } else {
            running_min.min(scaled)
        };
        p[entry.index] = running_min.min(1.0);
    }
}
