//! Multiple-testing p-value adjustment matching R's `stats::p.adjust`.
//!
//! `padjust` provides `#![no_std]`-compatible (with `alloc`) in-place
//! implementations of all seven canonical adjustment methods from R's
//! `stats::p.adjust`:
//!
//! - [`Method::Bonferroni`] — Bonferroni FWER correction
//! - [`Method::Holm`] — Holm–Bonferroni step-down FWER correction
//! - [`Method::Hochberg`] — Hochberg step-up FWER correction
//! - [`Method::Hommel`] — Hommel closed-testing FWER correction (implemented in
//!   O(*n* log *n*) time via Meijer, Krebs, & Goeman, 2019)
//! - [`Method::BenjaminiHochberg`] ([`Method::BH`] / [`Method::FDR`]) —
//!   Benjamini–Hochberg FDR correction
//! - [`Method::BenjaminiYekutieli`] ([`Method::BY`]) — Benjamini–Yekutieli FDR
//!   correction under arbitrary dependence
//! - [`Method::None`] — pass-through (no adjustment)
//!
//! # Validation and R Parity
//!
//! - **Iterator input**: [`adjust`] and [`adjust_with_n`] accept any
//!   `IntoIterator<Item = &mut f64>`, including `&mut [f64]`, `&mut Vec<f64>`,
//!   `&mut [f64; N]`, and mapped struct fields such as
//!   `rows.iter_mut().map(|r| &mut r.p)`.
//! - **Domain validation**: Every non-`NaN` p-value must lie in `[0.0, 1.0]`
//!   (rejecting `< 0.0`, `> 1.0`, and `±inf` with [`Error::InvalidPValue`]
//!   before mutating any element).
//! - **`NaN` handling**: `NaN` values are left untouched and excluded from
//!   adjustment. When `n` is omitted, it defaults to the number of **non-`NaN`**
//!   values (matching R's lazy `n = length(p)` after filtering `!is.na(p)`).
//! - **Comparison count `n`**: Explicit `n` must satisfy `n >= non_nan_len`,
//!   otherwise [`Error::InvalidCount`] is returned without mutating any
//!   element.
//!
//! # Examples
//!
//! ```
//! use padjust::{Method, adjust, adjust_with_n};
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut p = [0.001, 0.01, 0.04, 0.2];
//! adjust(&mut p, Method::BH)?;
//! assert!((p[0] - 0.004).abs() < 1e-12);
//! assert!((p[1] - 0.020).abs() < 1e-12);
//! assert!((p[2] - 0.053_333_333_333_333_34).abs() < 1e-12);
//! assert!((p[3] - 0.200).abs() < 1e-12);
//!
//! // Explicit comparison count larger than the observed subset:
//! let mut subset = [0.01, 0.05];
//! adjust_with_n(&mut subset, Method::Bonferroni, 10)?;
//! assert_eq!(subset, [0.1, 0.5]);
//!
//! // Adjust struct fields in place:
//! struct TestResult { p: f64 }
//! let mut rows = [TestResult { p: 0.01 }, TestResult { p: 0.04 }];
//! adjust(rows.iter_mut().map(|r| &mut r.p), Method::BH)?;
//! assert!((rows[0].p - 0.02).abs() < 1e-12);
//! assert!((rows[1].p - 0.04).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

#![no_std]
#![warn(missing_docs)]

extern crate alloc;

mod algorithms;
mod error;
mod method;

pub use crate::error::Error;
pub use crate::method::Method;

/// Adjusts p-values in place for multiple comparisons using `method`.
///
/// Equivalent to [`method.adjust(p)`](Method::adjust). Accepts any iterator
/// yielding `&mut f64` (`&mut [f64]`, `&mut Vec<f64>`, `&mut [f64; N]`, mapped
/// fields, etc.). The number of comparisons `n` defaults to the count of
/// non-`NaN` values, and `NaN` entries are left untouched.
///
/// # Errors
///
/// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
/// `[0.0, 1.0]` (including `±inf`). On error, no elements are modified.
///
/// # Examples
///
/// ```
/// use padjust::{Method, adjust};
///
/// # fn main() -> Result<(), padjust::Error> {
/// let mut p = [0.01, f64::NAN, 0.04];
/// adjust(&mut p, Method::Bonferroni)?;
/// assert!((p[0] - 0.02).abs() < 1e-12);
/// assert!(p[1].is_nan());
/// assert!((p[2] - 0.08).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[inline]
pub fn adjust<'a, I>(p: I, method: Method) -> Result<(), Error>
where
    I: IntoIterator<Item = &'a mut f64>,
{
    method.adjust(p)
}

/// Adjusts p-values in place for multiple comparisons using `method` and an
/// explicit total number of comparisons `n`.
///
/// Equivalent to [`method.adjust_with_n(p, n)`](Method::adjust_with_n). `n`
/// may be greater than the number of non-`NaN` values yielded by `p`, and
/// `NaN` entries are left untouched.
///
/// # Errors
///
/// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
/// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
/// smaller than the number of non-`NaN` values in `p`. On error, no elements
/// are modified.
///
/// # Examples
///
/// ```
/// use padjust::{Method, adjust_with_n};
///
/// # fn main() -> Result<(), padjust::Error> {
/// let mut p = [0.01, 0.04];
/// adjust_with_n(&mut p, Method::Holm, 5)?;
/// assert!((p[0] - 0.05).abs() < 1e-12);
/// assert!((p[1] - 0.16).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[inline]
pub fn adjust_with_n<'a, I>(p: I, method: Method, n: usize) -> Result<(), Error>
where
    I: IntoIterator<Item = &'a mut f64>,
{
    method.adjust_with_n(p, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_types_are_send_sync_static() {
        // Guard public types against accidental `Send`/`Sync`/`'static` regressions.
        const fn assert_send_sync_static<T: Send + Sync + 'static>() {}

        assert_send_sync_static::<Method>();
        assert_send_sync_static::<Error>();
    }
}
