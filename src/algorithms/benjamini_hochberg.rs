use super::min_non_nan;

pub(crate) fn benjamini_hochberg(slots: &mut [&mut f64], n: usize) {
    let lp = slots.len();
    let nf = n as f64;
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // R: i <- lp:1L; n / i * p[o]
        let rank = (lp - step) as f64;
        running_min = min_non_nan(running_min, (nf / rank) * **slot);
        **slot = running_min;
    }
}
