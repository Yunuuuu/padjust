pub(crate) fn bonferroni(p: &mut [f64], n: usize) {
    let nf = n as f64;
    for val in p.iter_mut() {
        if !val.is_nan() {
            *val = (nf * *val).min(1.0);
        }
    }
}
