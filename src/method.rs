use alloc::borrow::ToOwned;
use core::fmt;
use core::str::FromStr;

use crate::algorithms;
use crate::error::Error;

/// Multiple-testing p-value adjustment method.
///
/// Mirrors the canonical methods of R's `stats::p.adjust`. Associated constants
/// [`Method::BH`], [`Method::BY`], and [`Method::FDR`] are provided as
/// convenient aliases.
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

    /// All canonical adjustment methods, in the same order as R's
    /// `stats::p.adjust.methods` (excluding the `"fdr"` alias).
    pub const ALL: &[Self] = &[
        Self::Holm,
        Self::Hochberg,
        Self::Hommel,
        Self::Bonferroni,
        Self::BenjaminiHochberg,
        Self::BenjaminiYekutieli,
        Self::None,
    ];

    /// Returns R's canonical method name for this variant.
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
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Holm => "holm",
            Self::Hochberg => "hochberg",
            Self::Hommel => "hommel",
            Self::Bonferroni => "bonferroni",
            Self::BenjaminiHochberg => "BH",
            Self::BenjaminiYekutieli => "BY",
            Self::None => "none",
        }
    }

    /// Adjusts `p` in place using this method, with `n` defaulting to the
    /// number of non-`NaN` values in `p`.
    ///
    /// `NaN` entries are preserved in their original positions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`). On error, `p` is guaranteed to remain
    /// unmodified.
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
    pub fn adjust(self, p: &mut [f64]) -> Result<(), Error> {
        let non_nan_len = validate_and_count(p)?;
        self.dispatch(p, non_nan_len, non_nan_len);
        Ok(())
    }

    /// Adjusts `p` in place using this method and an explicit total number of
    /// comparisons `n`.
    ///
    /// `n` may be greater than the number of non-`NaN` values in `p`. `NaN`
    /// entries are preserved in their original positions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if any non-`NaN` entry is outside
    /// `[0.0, 1.0]` (including `±inf`), or [`Error::InvalidCount`] if `n` is
    /// smaller than the number of non-`NaN` values in `p`. On error, `p` is
    /// guaranteed to remain unmodified.
    ///
    /// # Examples
    ///
    /// ```
    /// use padjust::Method;
    ///
    /// # fn main() -> Result<(), padjust::Error> {
    /// let mut p = [0.01, 0.04];
    /// Method::Holm.adjust_with_n(&mut p, 5)?;
    /// assert!((p[0] - 0.05).abs() < 1e-12);
    /// assert!((p[1] - 0.16).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjust_with_n(self, p: &mut [f64], n: usize) -> Result<(), Error> {
        let non_nan_len = validate_and_count(p)?;
        if n < non_nan_len {
            return Err(Error::InvalidCount {
                n,
                min_n: non_nan_len,
            });
        }

        self.dispatch(p, n, non_nan_len);
        Ok(())
    }

    #[inline(always)]
    fn dispatch(self, p: &mut [f64], n: usize, non_nan_len: usize) {
        if n <= 1 || non_nan_len == 0 {
            return;
        }

        match self {
            Self::Bonferroni => algorithms::bonferroni(p, n),
            Self::Holm => algorithms::holm(p, n, non_nan_len),
            Self::Hochberg => algorithms::hochberg(p, n, non_nan_len),
            Self::Hommel => algorithms::hommel(p, n, non_nan_len),
            Self::BenjaminiHochberg => algorithms::benjamini_hochberg(p, n, non_nan_len),
            Self::BenjaminiYekutieli => algorithms::benjamini_yekutieli(p, n, non_nan_len),
            Self::None => {}
        }
    }
}

#[inline]
fn validate_and_count(p: &[f64]) -> Result<usize, Error> {
    let mut non_nan_len = 0_usize;
    for (index, &value) in p.iter().enumerate() {
        if !value.is_nan() {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::InvalidPValue { index, value });
            }
            non_nan_len += 1;
        }
    }
    Ok(non_nan_len)
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Method {
    type Err = Error;

    /// Parses a method name case-insensitively.
    ///
    /// Accepts all R `stats::p.adjust` names (`"holm"`, `"hochberg"`,
    /// `"hommel"`, `"bonferroni"`, `"BH"`, `"BY"`, `"fdr"`, `"none"`) as well
    /// as full hyphenated/underscored names (`"benjamini-hochberg"`,
    /// `"benjamini_hochberg"`, `"benjamini-yekutieli"`,
    /// `"benjamini_yekutieli"`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ParseMethod`] if `s` does not match any supported name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("holm") {
            Ok(Self::Holm)
        } else if s.eq_ignore_ascii_case("hochberg") {
            Ok(Self::Hochberg)
        } else if s.eq_ignore_ascii_case("hommel") {
            Ok(Self::Hommel)
        } else if s.eq_ignore_ascii_case("bonferroni") {
            Ok(Self::Bonferroni)
        } else if s.eq_ignore_ascii_case("bh")
            || s.eq_ignore_ascii_case("fdr")
            || s.eq_ignore_ascii_case("benjamini-hochberg")
            || s.eq_ignore_ascii_case("benjamini_hochberg")
        {
            Ok(Self::BenjaminiHochberg)
        } else if s.eq_ignore_ascii_case("by")
            || s.eq_ignore_ascii_case("benjamini-yekutieli")
            || s.eq_ignore_ascii_case("benjamini_yekutieli")
        {
            Ok(Self::BenjaminiYekutieli)
        } else if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(Error::ParseMethod {
                input: s.to_owned(),
            })
        }
    }
}
