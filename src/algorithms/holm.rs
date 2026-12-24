use super::{clamp_one, max_non_nan};

pub(crate) fn holm(slots: &mut [&mut f64], n: usize) {
    // R: i <- seq_len(lp); pmin(1, cummax((n - i + 1L) * p[o]))
    let mut running_max = 0.0_f64;
    for (step, slot) in slots.iter_mut().enumerate() {
        let factor = (n - step) as f64;
        running_max = max_non_nan(running_max, factor * **slot);
        **slot = clamp_one(running_max);
    }
}
