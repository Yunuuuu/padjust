use super::min_non_nan;

pub(crate) fn benjamini_yekutieli(slots: &mut [&mut f64], n: usize) {
    // Fast2Sum (valid since `sum >= 1.0 > term` for k >= 2) matches R's
    // extended-precision `sum(1L / (1L:n))`.
    let mut sum = 1.0_f64;
    let mut comp = 0.0_f64;
    for k in 2..=n {
        let term = 1.0 / (k as f64);
        let next = sum + term;
        comp += (sum - next) + term;
        sum = next;
    }
    let qn = (sum + comp) * (n as f64);

    let lp = slots.len();
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // R: i <- lp:1L; q * n / i * p[o]
        let rank = (lp - step) as f64;
        running_min = min_non_nan(running_min, (qn / rank) * **slot);
        **slot = running_min;
    }
}
