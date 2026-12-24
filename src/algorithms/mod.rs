mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
mod hommel;

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
pub(crate) use hommel::hommel;

use crate::Float;

// Branchless min/max/clamp helpers for inputs already guaranteed non-`NaN`.
#[inline]
fn clamp_one<T: Float>(x: T) -> T {
    if x < T::ONE { x } else { T::ONE }
}

#[inline]
fn min_non_nan<T: Float>(a: T, b: T) -> T {
    if a < b { a } else { b }
}

#[inline]
fn max_non_nan<T: Float>(a: T, b: T) -> T {
    if a > b { a } else { b }
}
