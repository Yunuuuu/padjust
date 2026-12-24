mod benjamini_hochberg;
mod benjamini_yekutieli;
mod bonferroni;
mod hochberg;
mod holm;
#[cfg(feature = "std")]
mod holm_sidak;
mod hommel;
mod qvalue;
#[cfg(feature = "std")]
mod sidak;
mod two_stage;

pub(crate) use benjamini_hochberg::benjamini_hochberg;
pub(crate) use benjamini_yekutieli::benjamini_yekutieli;
pub(crate) use bonferroni::{bonferroni, bonferroni_iter};
pub(crate) use hochberg::hochberg;
pub(crate) use holm::holm;
#[cfg(feature = "std")]
pub(crate) use holm_sidak::holm_sidak;
pub(crate) use hommel::hommel;
pub use qvalue::Pi0;
pub(crate) use qvalue::qvalue;
#[cfg(feature = "std")]
pub(crate) use sidak::{sidak, sidak_iter};
pub use two_stage::Alpha;
pub(crate) use two_stage::{two_stage_bh, two_stage_bky};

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

/// Evaluates `1 - (1 - p)^exp` via `-expm1(exp * ln1p(-p))` to avoid
/// catastrophic cancellation for small `p` (`p` in `[0.0, 1.0]`, `exp >= 1.0`).
#[cfg(feature = "std")]
#[inline]
fn sidak_scale<T: Float>(p: T, exp: T) -> T {
    clamp_one(-((-p).ln_1p() * exp).exp_m1())
}
