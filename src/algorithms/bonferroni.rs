use super::clamp_one;

pub(crate) fn bonferroni(slots: &mut [&mut f64], n: usize) {
    // R: pmin(1, n * p)
    let nf = n as f64;
    for slot in slots.iter_mut() {
        **slot = clamp_one(nf * **slot);
    }
}
