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

// Branchless min/max/clamp helpers for inputs already guaranteed non-`NaN`.
#[inline]
fn clamp_one(x: f64) -> f64 {
    if x < 1.0 { x } else { 1.0 }
}

#[inline]
fn min_non_nan(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline]
fn max_non_nan(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}
