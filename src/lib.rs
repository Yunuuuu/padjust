//! Multiple-testing p-value adjustment in Rust.
//!
//! Use [`Method::adjust`] for slices or [`Method::adjust_iter`] for iterators
//! of mutable references. Both adjust p-values in place and leave `NaN` values
//! untouched. By default, `n` is the number of non-`NaN` p-values.
//!
//! All methods compute in `f64` and round `f32` results only on write-back.
//! The crate supports `no_std` with `alloc`.
//!
//! # Methods
//!
//! Methods shared with R's `stats::p.adjust` agree up to floating-point rounding.
//!
//! - [`Method::Bonferroni`] — Bonferroni FWER correction
//! - [`Method::Holm`] — Holm–Bonferroni step-down FWER correction
//! - [`Method::Hochberg`] — Hochberg step-up FWER correction
//! - [`Method::Hommel`] — Hommel closed-testing FWER correction
//! - [`Method::BenjaminiHochberg`] ([`Method::BH`] / [`Method::FDR`]) —
//!   Benjamini–Hochberg FDR correction
//! - [`Method::BenjaminiYekutieli`] ([`Method::BY`]) — Benjamini–Yekutieli FDR
//!   correction under arbitrary dependence
//! - [`Method::QValue`] — Storey's q-value adaptive FDR correction with
//!   configurable [`Pi0`] estimation
//! - [`Method::TwoStageBH`] / [`Method::TwoStageBKY`] — two-stage adaptive FDR
//!   procedures (Benjamini, Krieger, & Yekutieli, 2006) at nominal [`Alpha`]
//! - `Method::Sidak` *(requires `std`, enabled by default)* — Šidák FWER
//!   correction
//! - `Method::HolmSidak` *(requires `std`, enabled by default)* — Holm–Šidák
//!   step-down FWER correction
//! - [`Method::None`] — pass-through (no adjustment)
//!
//! # Examples
//!
//! ```
//! use padjust::Method;
//!
//! # fn main() -> Result<(), padjust::Error> {
//! let mut p = [0.001_f64, 0.01, 0.04, 0.2];
//! Method::BH.adjust(&mut p)?;
//! assert!((p[0] - 0.004).abs() < 1e-12);
//! assert!((p[1] - 0.020).abs() < 1e-12);
//! assert!((p[2] - 0.053_333_333_333_333_34).abs() < 1e-12);
//! assert!((p[3] - 0.200).abs() < 1e-12);
//!
//! // Explicit comparison count larger than the observed subset:
//! let mut subset = [0.01_f64, 0.05];
//! Method::Bonferroni.adjust_with_n(&mut subset, 10)?;
//! assert_eq!(subset, [0.1, 0.5]);
//!
//! // Adjust `f32` values in place:
//! let mut p32 = [0.01_f32, 0.04];
//! Method::BH.adjust(&mut p32)?;
//! assert!((p32[0] - 0.02).abs() < 1e-6);
//! assert!((p32[1] - 0.04).abs() < 1e-6);
//! # Ok(())
//! # }
//! ```

#![no_std]
#![warn(missing_docs)]

extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;

use alloc::borrow::ToOwned;
use core::fmt;
use core::str::FromStr;

mod algorithms;
mod error;
mod float;

pub use crate::algorithms::{Alpha, Pi0};
pub use crate::error::Error;
pub use crate::float::Float;

/// Multiple-testing p-value adjustment method.
///
/// Associated constants [`Method::BH`], [`Method::BY`], and [`Method::FDR`]
/// are provided as convenient aliases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Method {
    /// Holm–Bonferroni step-down method (Holm, 1979) controlling the FWER.
    Holm,
    /// Hochberg step-up method (Hochberg, 1988) controlling the FWER under
    /// independence or non-negative dependence.
    Hochberg,
    /// Hommel closed-testing method (Hommel, 1988) controlling the FWER under
    /// independence or non-negative dependence.
    Hommel,
    /// Bonferroni correction multiplying each p-value by `n`, controlling the
    /// FWER under arbitrary dependence.
    Bonferroni,
    /// Benjamini–Hochberg step-up procedure (1995) controlling the FDR under
    /// independence or PRDS. Also aliased as [`Method::BH`] and [`Method::FDR`].
    BenjaminiHochberg,
    /// Benjamini–Yekutieli step-up procedure (2001) controlling the FDR under
    /// arbitrary dependence. Also aliased as [`Method::BY`].
    BenjaminiYekutieli,
    /// Storey's q-value adaptive FDR procedure (Storey, 2002; Storey &
    /// Tibshirani, 2003) using the given [`Pi0`] estimator.
    QValue(Pi0),
    /// Two-stage adaptive Benjamini–Hochberg FDR procedure (Benjamini, Krieger,
    /// & Yekutieli, 2006; `statsmodels`'s `fdr_tsbh`) at nominal level [`Alpha`].
    ///
    /// Adjusted p-values depend on the chosen [`Alpha`] and are intended for
    /// rejection decisions (`p_adj <= alpha.get()`) at that level rather than
    /// reuse across different thresholds.
    TwoStageBH(Alpha),
    /// Two-stage sharpened Benjamini–Krieger–Yekutieli FDR procedure
    /// (Definition 6 of Benjamini, Krieger, & Yekutieli, 2006; `statsmodels`'s
    /// `fdr_tsbky`) at nominal level [`Alpha`].
    ///
    /// Adjusted p-values depend on the chosen [`Alpha`] and are intended for
    /// rejection decisions (`p_adj <= alpha.get()`) at that level rather than
    /// reuse across different thresholds.
    TwoStageBKY(Alpha),
    /// Šidák correction (`1 - (1 - p)^n`, Šidák, 1967) controlling the FWER
    /// under independence or non-negative dependence.
    ///
    /// Requires the `std` feature (enabled by default).
    #[cfg(feature = "std")]
    Sidak,
    /// Holm–Šidák step-down method controlling the FWER under independence or
    /// non-negative dependence.
    ///
    /// Requires the `std` feature (enabled by default).
    #[cfg(feature = "std")]
    HolmSidak,
    /// Pass-through; leaves the input p-values unchanged.
    None,
}

impl Method {
    /// Alias for [`Method::BenjaminiHochberg`].
    pub const BH: Self = Self::BenjaminiHochberg;

    /// Alias for [`Method::BenjaminiYekutieli`].
    pub const BY: Self = Self::BenjaminiYekutieli;

    /// Alias for [`Method::BenjaminiHochberg`] (matches R's `"fdr"`).
    pub const FDR: Self = Self::BenjaminiHochberg;

    /// All supported adjustment methods (with default configuration for
    /// parameterized methods).
    pub const ALL: &[Self] = &[
        Self::Holm,
        Self::Hochberg,
        Self::Hommel,
        Self::Bonferroni,
        Self::BenjaminiHochberg,
        Self::BenjaminiYekutieli,
        #[cfg(feature = "std")]
        Self::Sidak,
        #[cfg(feature = "std")]
        Self::HolmSidak,
        Self::QValue(Pi0::bootstrap()),
        Self::TwoStageBH(Alpha::DEFAULT),
        Self::TwoStageBKY(Alpha::DEFAULT),
        Self::None,
    ];

    /// Returns the canonical name for this method.
    ///
    /// Parameterized variants (`QValue`, `TwoStageBH`, `TwoStageBKY`) return
    /// their method name without encoding their [`Pi0`] or [`Alpha`] parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// assert_eq!(Method::BenjaminiHochberg.as_str(), "BH");
    /// assert_eq!(Method::FDR.as_str(), "BH");
    /// assert_eq!(Method::Holm.as_str(), "holm");
    /// ```
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BenjaminiHochberg => "BH",
            Self::Bonferroni => "bonferroni",
            Self::Holm => "holm",
            Self::QValue(_) => "qvalue",
            Self::BenjaminiYekutieli => "BY",
            #[cfg(feature = "std")]
            Self::Sidak => "sidak",
            #[cfg(feature = "std")]
            Self::HolmSidak => "holm-sidak",
            Self::Hochberg => "hochberg",
            Self::Hommel => "hommel",
            Self::TwoStageBKY(_) => "tsbky",
            Self::TwoStageBH(_) => "tsbh",
            Self::None => "none",
        }
    }

    /// Adjusts p-values in place with `n` defaulting to the non-`NaN` count.
    ///
    /// Accepts any contiguous slice of `f32` or `f64` (`&mut [T]`,
    /// `&mut Vec<T>`, `&mut [T; N]`). `NaN` entries are left untouched. For
    /// arbitrary iterators yielding `&mut T`, see [`Method::adjust_iter`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`). On error, no elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01, f64::NAN, 0.04];
    /// Method::Bonferroni.adjust(&mut p)?;
    /// assert!((p[0] - 0.02).abs() < 1e-12);
    /// assert!(p[1].is_nan());
    /// assert!((p[2] - 0.08).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust<T: Float>(self, p: &mut [T]) -> Result<(), Error> {
        self.dispatch(p, None)
    }

    /// Adjusts p-values in place with an explicit comparison count `n`.
    ///
    /// `n` may exceed the number of non-`NaN` values in `p`. `NaN` entries are
    /// left untouched. For arbitrary iterators yielding `&mut T`, see
    /// [`Method::adjust_iter_with_n`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
    /// smaller than the number of non-`NaN` values in `p`. On error, no
    /// elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.04];
    /// Method::Holm.adjust_with_n(&mut p, 5)?;
    /// assert!((p[0] - 0.05).abs() < 1e-12);
    /// assert!((p[1] - 0.16).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_with_n<T: Float>(self, p: &mut [T], n: usize) -> Result<(), Error> {
        self.dispatch(p, Some(n))
    }

    #[inline]
    fn dispatch<T: Float>(self, p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
        match self {
            Self::Bonferroni => algorithms::bonferroni(p, explicit_n),
            #[cfg(feature = "std")]
            Self::Sidak => algorithms::sidak(p, explicit_n),
            Self::None => algorithms::none(p, explicit_n),
            other => other.dispatch_iter(p.iter_mut(), explicit_n),
        }
    }

    /// Adjusts p-values yielded by an iterator in place with `n` defaulting to
    /// the non-`NaN` count.
    ///
    /// When your input is already a contiguous slice, prefer [`Method::adjust`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`). On error, no elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.99, 0.04];
    /// Method::Bonferroni.adjust_iter(p.iter_mut().step_by(2))?;
    /// assert!((p[0] - 0.02).abs() < 1e-12);
    /// assert_eq!(p[1], 0.99);
    /// assert!((p[2] - 0.08).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_iter<'a, T, I>(self, p: I) -> Result<(), Error>
    where
        T: Float + 'a,
        I: IntoIterator<Item = &'a mut T>,
    {
        self.dispatch_iter(p.into_iter(), None)
    }

    /// Adjusts p-values yielded by an iterator in place with an explicit
    /// comparison count `n`.
    ///
    /// When your input is already a contiguous slice, prefer
    /// [`Method::adjust_with_n`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
    /// smaller than the number of non-`NaN` values yielded by `p`. On error, no
    /// elements are modified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01_f64, 0.99, 0.04];
    /// Method::Holm.adjust_iter_with_n(p.iter_mut().step_by(2), 5)?;
    /// assert!((p[0] - 0.05).abs() < 1e-12);
    /// assert_eq!(p[1], 0.99);
    /// assert!((p[2] - 0.16).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_iter_with_n<'a, T, I>(self, p: I, n: usize) -> Result<(), Error>
    where
        T: Float + 'a,
        I: IntoIterator<Item = &'a mut T>,
    {
        self.dispatch_iter(p.into_iter(), Some(n))
    }

    #[inline]
    fn dispatch_iter<'a, T, I>(self, iter: I, explicit_n: Option<usize>) -> Result<(), Error>
    where
        T: Float + 'a,
        I: Iterator<Item = &'a mut T>,
    {
        match self {
            Self::BenjaminiHochberg => algorithms::benjamini_hochberg(iter, explicit_n),
            Self::Bonferroni => algorithms::bonferroni_iter(iter, explicit_n),
            Self::Holm => algorithms::holm(iter, explicit_n),
            Self::QValue(pi0) => algorithms::qvalue(iter, explicit_n, pi0),
            Self::BenjaminiYekutieli => algorithms::benjamini_yekutieli(iter, explicit_n),
            #[cfg(feature = "std")]
            Self::Sidak => algorithms::sidak_iter(iter, explicit_n),
            #[cfg(feature = "std")]
            Self::HolmSidak => algorithms::holm_sidak(iter, explicit_n),
            Self::Hochberg => algorithms::hochberg(iter, explicit_n),
            Self::Hommel => algorithms::hommel(iter, explicit_n),
            Self::TwoStageBKY(alpha) => algorithms::two_stage_bky(iter, explicit_n, alpha),
            Self::TwoStageBH(alpha) => algorithms::two_stage_bh(iter, explicit_n, alpha),
            Self::None => algorithms::none_iter(iter, explicit_n),
        }
    }
}

impl fmt::Display for Method {
    /// Formats the canonical method name returned by [`Method::as_str`].
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Method {
    type Err = Error;

    /// Parses a method name case-insensitively.
    ///
    /// Accepts canonical names (`"holm"`, `"hochberg"`, `"hommel"`,
    /// `"bonferroni"`, `"BH"`, `"BY"`, `"fdr"`, `"qvalue"`, `"tsbh"`,
    /// `"tsbky"`, `"none"`, and with the `std` feature `"sidak"`,
    /// `"holm-sidak"`) as well as R / `statsmodels` aliases
    /// (`"simes-hochberg"`, `"fdr_bh"`, `"fdr_by"`, `"fdr_tsbh"`,
    /// `"fdr_tsbky"`, `"fdr_twostage"`, `"benjamini-hochberg"`,
    /// `"benjamini-yekutieli"`, `"storey"`, `"q-value"`, `"holm_sidak"`).
    ///
    /// Parameterized variants are constructed with their default parameters
    /// ([`Pi0::default`] for `QValue` and [`Alpha::default`] for `TwoStageBH`
    /// and `TwoStageBKY`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ParseMethod`] if `s` does not match any supported name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("bh")
            || s.eq_ignore_ascii_case("fdr")
            || s.eq_ignore_ascii_case("fdr_bh")
            || s.eq_ignore_ascii_case("fdr-bh")
            || s.eq_ignore_ascii_case("benjamini-hochberg")
            || s.eq_ignore_ascii_case("benjamini_hochberg")
        {
            return Ok(Self::BenjaminiHochberg);
        } else if s.eq_ignore_ascii_case("bonferroni") {
            return Ok(Self::Bonferroni);
        } else if s.eq_ignore_ascii_case("holm") {
            return Ok(Self::Holm);
        } else if s.eq_ignore_ascii_case("qvalue")
            || s.eq_ignore_ascii_case("q-value")
            || s.eq_ignore_ascii_case("q_value")
            || s.eq_ignore_ascii_case("storey")
        {
            return Ok(Self::QValue(Pi0::default()));
        } else if s.eq_ignore_ascii_case("by")
            || s.eq_ignore_ascii_case("fdr_by")
            || s.eq_ignore_ascii_case("fdr-by")
            || s.eq_ignore_ascii_case("benjamini-yekutieli")
            || s.eq_ignore_ascii_case("benjamini_yekutieli")
        {
            return Ok(Self::BenjaminiYekutieli);
        }

        #[cfg(feature = "std")]
        if s.eq_ignore_ascii_case("sidak") {
            return Ok(Self::Sidak);
        } else if s.eq_ignore_ascii_case("holm-sidak") || s.eq_ignore_ascii_case("holm_sidak") {
            return Ok(Self::HolmSidak);
        }

        if s.eq_ignore_ascii_case("hochberg")
            || s.eq_ignore_ascii_case("simes-hochberg")
            || s.eq_ignore_ascii_case("simes_hochberg")
        {
            Ok(Self::Hochberg)
        } else if s.eq_ignore_ascii_case("hommel") {
            Ok(Self::Hommel)
        } else if s.eq_ignore_ascii_case("tsbky")
            || s.eq_ignore_ascii_case("fdr_tsbky")
            || s.eq_ignore_ascii_case("fdr-tsbky")
            || s.eq_ignore_ascii_case("fdr_twostage")
            || s.eq_ignore_ascii_case("two-stage-bky")
            || s.eq_ignore_ascii_case("two_stage_bky")
        {
            Ok(Self::TwoStageBKY(Alpha::default()))
        } else if s.eq_ignore_ascii_case("tsbh")
            || s.eq_ignore_ascii_case("fdr_tsbh")
            || s.eq_ignore_ascii_case("fdr-tsbh")
            || s.eq_ignore_ascii_case("two-stage-bh")
            || s.eq_ignore_ascii_case("two_stage_bh")
        {
            Ok(Self::TwoStageBH(Alpha::default()))
        } else if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(Error::ParseMethod {
                input: s.to_owned(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn public_types_are_send_sync_static() {
        const fn assert_send_sync_static<T: Send + Sync + 'static>() {}

        assert_send_sync_static::<Method>();
        assert_send_sync_static::<Pi0>();
        assert_send_sync_static::<Alpha>();
        assert_send_sync_static::<Error>();
    }

    fn adjusted(p: &[f64], method: Method) -> Result<Vec<f64>, Error> {
        let mut out = p.to_vec();
        method.adjust(&mut out)?;
        Ok(out)
    }

    fn adjusted_with_n(p: &[f64], method: Method, n: usize) -> Result<Vec<f64>, Error> {
        let mut out = p.to_vec();
        method.adjust_with_n(&mut out, n)?;
        Ok(out)
    }

    fn assert_approx_eq(got: &[f64], want: &[f64], tol: f64, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{ctx}[{idx}]: expected NaN, got {g}");
            } else {
                assert!(
                    (g - w).abs() <= tol,
                    "{ctx}[{idx}]: got {g:?}, want {w:?} (diff {})",
                    (g - w).abs()
                );
            }
        }
    }

    #[test]
    fn method_aliases_and_all_roundtrip_display_and_parse() {
        assert_eq!(Method::BH, Method::BenjaminiHochberg);
        assert_eq!(Method::FDR, Method::BenjaminiHochberg);
        assert_eq!(Method::BY, Method::BenjaminiYekutieli);

        #[cfg(feature = "std")]
        assert_eq!(Method::ALL.len(), 12);
        #[cfg(not(feature = "std"))]
        assert_eq!(Method::ALL.len(), 10);
        for &method in Method::ALL {
            let s = method.to_string();
            assert_eq!(s, method.as_str());
            assert_eq!(s.parse::<Method>(), Ok(method));
        }
    }

    #[test]
    fn method_from_str_accepts_case_insensitive_aliases() {
        let parse_cases: &[(&str, Method)] = &[
            ("holm", Method::Holm),
            ("HOLM", Method::Holm),
            ("hochberg", Method::Hochberg),
            ("Hochberg", Method::Hochberg),
            ("simes-hochberg", Method::Hochberg),
            ("hommel", Method::Hommel),
            ("bonferroni", Method::Bonferroni),
            ("BH", Method::BenjaminiHochberg),
            ("bh", Method::BenjaminiHochberg),
            ("fdr", Method::BenjaminiHochberg),
            ("FDR", Method::BenjaminiHochberg),
            ("fdr_bh", Method::BenjaminiHochberg),
            ("benjamini-hochberg", Method::BenjaminiHochberg),
            ("Benjamini_Hochberg", Method::BenjaminiHochberg),
            ("BY", Method::BenjaminiYekutieli),
            ("by", Method::BenjaminiYekutieli),
            ("fdr_by", Method::BenjaminiYekutieli),
            ("benjamini-yekutieli", Method::BenjaminiYekutieli),
            ("Benjamini_Yekutieli", Method::BenjaminiYekutieli),
            ("qvalue", Method::QValue(Pi0::default())),
            ("Q-VALUE", Method::QValue(Pi0::default())),
            ("q_value", Method::QValue(Pi0::default())),
            ("storey", Method::QValue(Pi0::default())),
            ("tsbh", Method::TwoStageBH(Alpha::default())),
            ("fdr_tsbh", Method::TwoStageBH(Alpha::default())),
            ("two-stage-bh", Method::TwoStageBH(Alpha::default())),
            ("tsbky", Method::TwoStageBKY(Alpha::default())),
            ("fdr_tsbky", Method::TwoStageBKY(Alpha::default())),
            ("fdr_twostage", Method::TwoStageBKY(Alpha::default())),
            ("two-stage-bky", Method::TwoStageBKY(Alpha::default())),
            #[cfg(feature = "std")]
            ("sidak", Method::Sidak),
            #[cfg(feature = "std")]
            ("SIDAK", Method::Sidak),
            #[cfg(feature = "std")]
            ("holm-sidak", Method::HolmSidak),
            #[cfg(feature = "std")]
            ("Holm_Sidak", Method::HolmSidak),
            ("none", Method::None),
            ("NONE", Method::None),
        ];

        for &(input, expected) in parse_cases {
            assert_eq!(input.parse::<Method>(), Ok(expected), "input {input:?}");
        }
    }

    #[test]
    fn method_from_str_rejects_unknown_names() {
        for bad in ["", " ", " BH ", "unknown"] {
            assert_eq!(
                bad.parse::<Method>(),
                Err(Error::ParseMethod {
                    input: bad.to_owned(),
                })
            );
        }
    }

    #[test]
    fn adjust_and_adjust_iter_match_r_on_unsorted_input() {
        let p = [0.04, 0.001, 0.2, 0.01, 0.05];

        let cases: &[(Method, [f64; 5])] = &[
            (Method::Bonferroni, [0.2, 0.005, 1.0, 0.05, 0.25]),
            (Method::Holm, [0.12, 0.005, 0.2, 0.04, 0.12]),
            (Method::Hochberg, [0.1, 0.005, 0.2, 0.04, 0.1]),
            (Method::Hommel, [0.08, 0.005, 0.2, 0.04, 0.1]),
            (Method::BH, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
            (Method::FDR, [0.0625, 0.005, 0.2, 0.025, 0.0625]),
            (
                Method::BY,
                [
                    0.142_708_333_333_333_33,
                    0.011_416_666_666_666_667,
                    0.456_666_666_666_666_67,
                    0.057_083_333_333_333_33,
                    0.142_708_333_333_333_33,
                ],
            ),
            (Method::None, p),
        ];

        for &(method, expected) in cases {
            let mut buf = p;
            method.adjust(&mut buf).expect("valid p-values");
            assert_approx_eq(&buf, &expected, 1e-15, method.as_str());

            let mut via_iter = p;
            method.adjust_iter(&mut via_iter).expect("valid p-values");
            assert_approx_eq(&via_iter, &expected, 1e-15, method.as_str());
        }
    }

    #[test]
    fn adjust_with_n_accepts_non_nan_count_smaller_than_slice_len() {
        let mut p = [0.04, f64::NAN, 0.001, 0.2, f64::NAN, 0.01];
        Method::BH.adjust_with_n(&mut p, 4).expect("n == 4 non-NaN");
        assert_approx_eq(
            &p,
            &[
                0.053_333_333_333_333_33,
                f64::NAN,
                0.004,
                0.2,
                f64::NAN,
                0.02,
            ],
            1e-15,
            "explicit n == non_nan_len",
        );
    }

    #[test]
    fn adjust_handles_empty_and_all_nan_inputs() {
        for &method in Method::ALL {
            let mut empty: [f64; 0] = [];
            method.adjust(&mut empty).expect("empty");
            method.adjust_with_n(&mut empty, 0).expect("empty n=0");
            method.adjust_with_n(&mut empty, 5).expect("empty n=5");

            let mut all_nan = [f64::NAN, f64::NAN];
            method.adjust(&mut all_nan).expect("all nan");
            assert!(all_nan.iter().all(|x| x.is_nan()));
            method.adjust_with_n(&mut all_nan, 5).expect("all nan n=5");
            assert!(all_nan.iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    fn adjust_handles_single_non_nan_element() {
        for &method in Method::ALL {
            let mut single = [0.05_f64];
            method.adjust(&mut single).expect("single");

            let mut surrounded_by_nan = [f64::NAN, 0.25, f64::NAN];
            method
                .adjust(&mut surrounded_by_nan)
                .expect("single valid with NaNs");
            assert!(surrounded_by_nan[0].is_nan());
            assert!(surrounded_by_nan[2].is_nan());

            if matches!(method, Method::TwoStageBKY(_)) {
                // Default alpha = 0.05 scales by 1 + alpha = 1.05 even when n = 1.
                assert!((single[0] - 0.0525).abs() <= 1e-15, "{method}");
                assert!((surrounded_by_nan[1] - 0.2625).abs() <= 1e-15, "{method}");
            } else {
                assert_eq!(single[0].to_bits(), 0.05_f64.to_bits(), "{method}");
                assert_eq!(
                    surrounded_by_nan[1].to_bits(),
                    0.25_f64.to_bits(),
                    "{method}"
                );
            }
        }
    }

    #[test]
    fn adjust_preserves_endpoint_scalars() {
        for &method in Method::ALL {
            let mut zero = [0.0_f64];
            method.adjust(&mut zero).expect("zero");
            assert_eq!(zero[0].to_bits(), 0.0_f64.to_bits(), "{method}");

            let mut neg_zero = [-0.0_f64];
            method.adjust(&mut neg_zero).expect("neg zero");
            assert_eq!(neg_zero[0].to_bits(), (-0.0_f64).to_bits(), "{method}");

            let mut one = [1.0_f64];
            method.adjust(&mut one).expect("one");
            assert_eq!(one[0].to_bits(), 1.0_f64.to_bits(), "{method}");
        }
    }

    #[test]
    fn boundary_floats_stay_within_unit_interval() {
        let boundary = [
            f64::NAN,
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0 - f64::EPSILON,
            1.0,
            f64::NAN,
        ];

        for &method in Method::ALL {
            let mut got = boundary;
            method.adjust(&mut got).expect("all boundary values valid");
            assert!(got[0].is_nan());
            assert!(got[7].is_nan());
            for (idx, (&raw, &adj)) in boundary[1..7].iter().zip(&got[1..7]).enumerate() {
                assert!(
                    (0.0..=1.0).contains(&adj),
                    "method={method} idx={idx} raw={raw:?} adj={adj:?}"
                );
                if !matches!(
                    method,
                    Method::QValue(_) | Method::TwoStageBH(_) | Method::TwoStageBKY(_)
                ) {
                    assert!(
                        adj >= raw,
                        "method={method} idx={idx}: adj {adj:?} < raw {raw:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn adjust_rejects_invalid_p_values_atomically() {
        let invalid_values = [
            -1e-16,
            -0.5,
            1.0 + f64::EPSILON,
            1.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for &bad in &invalid_values {
            for &method in Method::ALL {
                let mut buf = [0.01, f64::NAN, bad, 0.2];
                assert_eq!(
                    method.adjust(&mut buf),
                    Err(Error::InvalidPValue {
                        index: 2,
                        value: bad,
                    })
                );
                assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
                assert!(buf[1].is_nan());
                assert_eq!(buf[2].to_bits(), bad.to_bits());
                assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());
            }
        }
    }

    #[test]
    fn adjust_rejects_late_invalid_p_value_atomically() {
        let mut p = vec![0.01_f64; 500];
        p[499] = 1.0 + f64::EPSILON;
        let snapshot = p.clone();
        for &method in Method::ALL {
            assert_eq!(
                method.adjust(&mut p),
                Err(Error::InvalidPValue {
                    index: 499,
                    value: 1.0 + f64::EPSILON,
                })
            );
            assert_eq!(p, snapshot);
        }
    }

    #[test]
    fn adjust_rejects_invalid_count_atomically() {
        let mut buf = [0.01, f64::NAN, 0.04, 0.2];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut buf, 2),
                Err(Error::InvalidCount { n: 2, min_n: 3 })
            );
            assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
            assert!(buf[1].is_nan());
            assert_eq!(buf[2].to_bits(), 0.04_f64.to_bits());
            assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());

            let mut single = [0.5_f64];
            assert_eq!(
                method.adjust_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(single[0].to_bits(), 0.5_f64.to_bits());
        }
    }

    #[test]
    fn adjust_prioritizes_invalid_p_value_over_invalid_count() {
        let mut both_bad = [0.1, 0.2, 1.5, 0.4];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut both_bad, 1),
                Err(Error::InvalidPValue {
                    index: 2,
                    value: 1.5,
                })
            );
            assert_eq!(
                both_bad.map(f64::to_bits),
                [0.1_f64, 0.2, 1.5, 0.4].map(f64::to_bits)
            );
        }
    }

    #[test]
    fn adjust_iter_updates_struct_fields_via_map() {
        struct PValue {
            p: f64,
        }

        let mut values = [
            PValue { p: 0.04 },
            PValue { p: f64::NAN },
            PValue { p: 0.001 },
            PValue { p: 0.2 },
            PValue { p: 0.01 },
        ];
        Method::BH
            .adjust_iter(values.iter_mut().map(|v| &mut v.p))
            .expect("valid");
        let got: Vec<f64> = values.iter().map(|v| v.p).collect();
        assert_approx_eq(
            &got,
            &[0.053_333_333_333_333_33, f64::NAN, 0.004, 0.2, 0.02],
            1e-15,
            "struct field iterator",
        );
    }

    #[test]
    fn adjust_iter_updates_strided_elements_without_touching_others() {
        let mut strided = [0.01, 0.77, 0.04, 0.88, 0.2, 0.99];
        Method::Holm
            .adjust_iter(strided.iter_mut().step_by(2))
            .expect("valid strided");
        assert_approx_eq(
            &[strided[0], strided[2], strided[4]],
            &[0.03, 0.08, 0.2],
            1e-15,
            "strided even",
        );
        assert_eq!(strided[1].to_bits(), 0.77_f64.to_bits());
        assert_eq!(strided[3].to_bits(), 0.88_f64.to_bits());
        assert_eq!(strided[5].to_bits(), 0.99_f64.to_bits());
    }

    #[test]
    fn adjust_iter_updates_nested_rows_via_flatten() {
        let mut matrix = [vec![0.04, 0.001], vec![0.2, 0.01, 0.05]];
        Method::BH
            .adjust_iter(matrix.iter_mut().flatten())
            .expect("valid flattened");
        assert_approx_eq(&matrix[0], &[0.0625, 0.005], 1e-15, "row 0");
        assert_approx_eq(&matrix[1], &[0.2, 0.025, 0.0625], 1e-15, "row 1");
    }

    fn unit_pvalues(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(0.0_f64..=1.0_f64, 0..=max_len)
    }

    fn pvalues_with_nans(max_len: usize) -> impl Strategy<Value = Vec<f64>> {
        let elem = prop_oneof![
            8 => 0.0_f64..=1.0_f64,
            1 => (1_u64..=16_u64).prop_map(f64::from_bits),
            1 => Just(0.0_f64),
            1 => Just(1.0_f64),
            2 => Just(f64::NAN),
        ];
        prop::collection::vec(elem, 0..=max_len)
    }

    proptest! {
        #[test]
        fn unit_interval_bounds_and_monotonicity(
            p in unit_pvalues(64),
            extra_n in 0_usize..=20,
        ) {
            let n = p.len() + extra_n;
            for &method in Method::ALL {
                let adj = adjusted_with_n(&p, method, n).expect("valid");
                prop_assert_eq!(adj.len(), p.len());

                for (i, (&raw, &val)) in p.iter().zip(adj.iter()).enumerate() {
                    let lo = if matches!(
                        method,
                        Method::QValue(_) | Method::TwoStageBH(_) | Method::TwoStageBKY(_)
                    ) {
                        0.0
                    } else {
                        raw - 1e-15
                    };
                    prop_assert!(
                        val >= lo && val <= 1.0,
                        "method={method} i={i} raw={raw} adj={val}"
                    );
                }

                for i in 0..p.len() {
                    for j in 0..p.len() {
                        if p[i] <= p[j] {
                            prop_assert!(
                                adj[i] <= adj[j] + 1e-14,
                                "method={method} p[{i}]={} <= p[{j}]={} but adj {} > {}",
                                p[i], p[j], adj[i], adj[j]
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn inter_method_dominance_inequalities(
            p in unit_pvalues(48),
            extra_n in 0_usize..=16,
        ) {
            let n = p.len() + extra_n;
            let bonf = adjusted_with_n(&p, Method::Bonferroni, n).expect("valid");
            let holm = adjusted_with_n(&p, Method::Holm, n).expect("valid");
            let hoch = adjusted_with_n(&p, Method::Hochberg, n).expect("valid");
            let homm = adjusted_with_n(&p, Method::Hommel, n).expect("valid");
            let bh = adjusted_with_n(&p, Method::BH, n).expect("valid");
            let by = adjusted_with_n(&p, Method::BY, n).expect("valid");
            let qv_boot = adjusted_with_n(&p, Method::QValue(Pi0::bootstrap()), n).expect("valid");
            let qv_smooth = adjusted_with_n(&p, Method::QValue(Pi0::smoother()), n).expect("valid");
            let qv_lam =
                adjusted_with_n(&p, Method::QValue(Pi0::lambda(0.5).expect("valid")), n)
                    .expect("valid");
            let qv_fixed =
                adjusted_with_n(&p, Method::QValue(Pi0::fixed(0.7).expect("valid")), n)
                    .expect("valid");
            let alpha = Alpha::default();
            let tsbh = adjusted_with_n(&p, Method::TwoStageBH(alpha), n).expect("valid");
            let tsbky = adjusted_with_n(&p, Method::TwoStageBKY(alpha), n).expect("valid");
            #[cfg(feature = "std")]
            let sidak = adjusted_with_n(&p, Method::Sidak, n).expect("valid");
            #[cfg(feature = "std")]
            let holm_sidak = adjusted_with_n(&p, Method::HolmSidak, n).expect("valid");

            let eps = 1e-13;
            for i in 0..p.len() {
                prop_assert!(bonf[i] + eps >= holm[i], "bonf < holm at {i}");
                prop_assert!(holm[i] + eps >= hoch[i], "holm < hochberg at {i}");
                prop_assert!(hoch[i] + eps >= homm[i], "hochberg < hommel at {i}");
                prop_assert!(homm[i] + eps >= bh[i], "hommel < bh at {i}");
                prop_assert!(by[i] + eps >= bh[i], "by < bh at {i}");
                prop_assert!(bh[i] + eps >= qv_boot[i], "bh < qvalue(bootstrap) at {i}");
                prop_assert!(bh[i] + eps >= qv_smooth[i], "bh < qvalue(smoother) at {i}");
                prop_assert!(bh[i] + eps >= qv_lam[i], "bh < qvalue(lambda) at {i}");
                prop_assert!(bh[i] + eps >= qv_fixed[i], "bh < qvalue(fixed) at {i}");
                prop_assert!(bh[i] + eps >= tsbh[i], "bh < tsbh at {i}");
                prop_assert!(
                    (1.0 + alpha.get()) * bh[i] + eps >= tsbky[i],
                    "(1+a)*bh < tsbky at {i}"
                );
                #[cfg(feature = "std")]
                {
                    prop_assert!(bonf[i] + eps >= sidak[i], "bonf < sidak at {i}");
                    prop_assert!(sidak[i] + eps >= holm_sidak[i], "sidak < holm_sidak at {i}");
                    prop_assert!(holm[i] + eps >= holm_sidak[i], "holm < holm_sidak at {i}");
                }
            }
        }

        #[test]
        fn permutation_invariance_and_default_n_equivalence(
            p in pvalues_with_nans(40),
        ) {
            let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
            let mut rev = p.clone();
            rev.reverse();

            for &method in Method::ALL {
                let fwd = adjusted(&p, method).expect("valid");
                let explicit = adjusted_with_n(&p, method, non_nan_len).expect("valid");
                let mut bwd = adjusted(&rev, method).expect("valid");
                bwd.reverse();

                for i in 0..p.len() {
                    if p[i].is_nan() {
                        prop_assert!(fwd[i].is_nan());
                        prop_assert!(explicit[i].is_nan());
                        prop_assert!(bwd[i].is_nan());
                    } else {
                        prop_assert_eq!(fwd[i].to_bits(), explicit[i].to_bits());
                        prop_assert!((fwd[i] - bwd[i]).abs() <= 1e-14);
                    }
                }
            }
        }

        #[test]
        fn monotonic_in_comparison_count_n(
            p in pvalues_with_nans(40),
            extra1 in 0_usize..=15,
            delta in 1_usize..=20,
        ) {
            let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
            let n1 = non_nan_len + extra1;
            let n2 = n1 + delta;

            for &method in Method::ALL {
                // Adaptive null-proportion methods can jump non-monotonically when `n` changes.
                if matches!(
                    method,
                    Method::QValue(_) | Method::TwoStageBH(_) | Method::TwoStageBKY(_)
                ) {
                    continue;
                }
                let a1 = adjusted_with_n(&p, method, n1).expect("valid");
                let a2 = adjusted_with_n(&p, method, n2).expect("valid");
                for (i, (&v1, &v2)) in a1.iter().zip(a2.iter()).enumerate() {
                    if v1.is_nan() {
                        prop_assert!(v2.is_nan());
                    } else {
                        prop_assert!(
                            v2 + 1e-14 >= v1,
                            "method={method} i={i} n1={n1} n2={n2}: {v2} < {v1}"
                        );
                    }
                }
            }
        }

        #[test]
        fn adjust_iter_matches_adjust_bit_exact(
            p in pvalues_with_nans(150),
            extra_n in 0_usize..=20,
        ) {
            let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
            let n = non_nan_len + extra_n;

            for &method in Method::ALL {
                let mut via_slice = p.clone();
                method.adjust_with_n(&mut via_slice, n).expect("valid");

                let mut via_iter = p.clone();
                method.adjust_iter_with_n(&mut via_iter, n).expect("valid");

                for (i, (&a, &b)) in via_slice.iter().zip(via_iter.iter()).enumerate() {
                    if a.is_nan() {
                        prop_assert!(b.is_nan(), "method={method} idx={i}");
                    } else {
                        prop_assert_eq!(a.to_bits(), b.to_bits(), "method={} idx={}", method, i);
                    }
                }
            }
        }

        #[test]
        fn f32_matches_f64_rounded_once(
            p in pvalues_with_nans_f32(48),
            extra_n in 0_usize..=20,
        ) {
            let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
            let n = non_nan_len + extra_n;
            let p64: Vec<f64> = p.iter().map(|&x| f64::from(x)).collect();

            for &method in Method::ALL {
                let mut got32 = p.clone();
                method.adjust_with_n(&mut got32, n).expect("valid f32");

                let mut want64 = p64.clone();
                method.adjust_with_n(&mut want64, n).expect("valid f64");

                for (i, (&g, &w)) in got32.iter().zip(want64.iter()).enumerate() {
                    #[expect(clippy::cast_possible_truncation, reason = "round the f64 result once")]
                    let want = if p[i].is_nan() { p[i] } else { w as f32 };
                    prop_assert_eq!(g.to_bits(), want.to_bits(), "method={} idx={}", method, i);
                    prop_assert!(p[i].is_nan() || (0.0..=1.0).contains(&g));
                }
            }
        }
    }

    fn pvalues_with_nans_f32(max_len: usize) -> impl Strategy<Value = Vec<f32>> {
        let elem = prop_oneof![
            8 => 0.0_f32..=1.0_f32,
            1 => (1_u32..=16_u32).prop_map(f32::from_bits),
            1 => Just(0.0_f32),
            1 => Just(-0.0_f32),
            1 => Just(1.0_f32),
            2 => (0x7f80_0001_u32..=0x7fff_ffff).prop_map(f32::from_bits),
        ];
        prop::collection::vec(elem, 0..=max_len)
    }

    #[test]
    fn adjust_f32_rejects_invalid_values_atomically() {
        let bad = 1.0_f32 + f32::EPSILON;
        for method in [Method::Bonferroni, Method::BH] {
            let mut buf = [0.01_f32, f32::NAN, bad, 0.2_f32];
            assert_eq!(
                method.adjust(&mut buf),
                Err(Error::InvalidPValue {
                    index: 2,
                    value: f64::from(bad),
                })
            );
            assert_eq!(buf[0].to_bits(), 0.01_f32.to_bits());
            assert!(buf[1].is_nan());
            assert_eq!(buf[2].to_bits(), bad.to_bits());
            assert_eq!(buf[3].to_bits(), 0.2_f32.to_bits());
        }
    }
}
