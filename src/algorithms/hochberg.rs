use super::min_non_nan;

pub(crate) fn hochberg(slots: &mut [&mut f64], n: usize) {
    let lp = slots.len();
    let base = n - lp + 1;
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // R: i <- lp:1L; (n - i + 1L) * p[o]
        let factor = (base + step) as f64;
        running_min = min_non_nan(running_min, factor * **slot);
        **slot = running_min;
    }
}
