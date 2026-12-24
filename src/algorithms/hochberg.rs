use super::{collect_non_nan, sort_descending_stable};

pub(crate) fn hochberg(p: &mut [f64], n: usize, non_nan_len: usize) {
    let mut entries = collect_non_nan(p, non_nan_len);
    sort_descending_stable(&mut entries);

    let mut running_min = f64::INFINITY;
    for (step, entry) in entries.iter().enumerate() {
        // R: i <- lp:1L; (n - i + 1L) * p[o]
        let factor = (n - non_nan_len + step + 1) as f64;
        let scaled = factor * entry.value;
        running_min = if step == 0 {
            scaled
        } else {
            running_min.min(scaled)
        };
        p[entry.index] = running_min.min(1.0);
    }
}
