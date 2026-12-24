mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
mod hommel;

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::bonferroni;
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
pub(crate) use hommel::hommel;

use alloc::vec::Vec;

#[derive(Clone, Copy)]
struct IndexedPValue {
    index: usize,
    value: f64,
}

fn collect_non_nan(p: &[f64], non_nan_len: usize) -> Vec<IndexedPValue> {
    let mut entries = Vec::with_capacity(non_nan_len);
    for (index, &value) in p.iter().enumerate() {
        if !value.is_nan() {
            entries.push(IndexedPValue { index, value });
        }
    }
    entries
}

fn sort_descending_stable(entries: &mut [IndexedPValue]) {
    // Matches R's `order(p, decreasing = TRUE)`: descending by value, ties in
    // ascending original-index order.
    entries.sort_by(|a, b| {
        b.value
            .total_cmp(&a.value)
            .then_with(|| a.index.cmp(&b.index))
    });
}
