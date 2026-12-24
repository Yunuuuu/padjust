use super::collect_non_nan;

pub(crate) fn holm(p: &mut [f64], n: usize, non_nan_len: usize) {
    let mut entries = collect_non_nan(p, non_nan_len);
    // Stable ascending sort matches R's `order(p)`.
    entries.sort_by(|a, b| a.value.total_cmp(&b.value));

    let mut running_max = f64::NEG_INFINITY;
    for (step, entry) in entries.iter().enumerate() {
        let factor = (n - step) as f64;
        let scaled = factor * entry.value;
        running_max = if step == 0 {
            scaled
        } else {
            running_max.max(scaled)
        };
        p[entry.index] = running_max.min(1.0);
    }
}
