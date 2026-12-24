use super::{collect_non_nan, sort_descending_stable};

pub(crate) fn benjamini_hochberg(p: &mut [f64], n: usize, non_nan_len: usize) {
    let mut entries = collect_non_nan(p, non_nan_len);
    sort_descending_stable(&mut entries);

    let nf = n as f64;
    let mut running_min = f64::INFINITY;
    for (step, entry) in entries.iter().enumerate() {
        // R: i <- lp:1L; n / i * p[o]
        let rank = (non_nan_len - step) as f64;
        let scaled = (nf / rank) * entry.value;
        running_min = if step == 0 {
            scaled
        } else {
            running_min.min(scaled)
        };
        p[entry.index] = running_min.min(1.0);
    }
}
