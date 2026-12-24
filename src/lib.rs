//! Multiple-testing p-value adjustment in Rust.
//!
//! `padjust` provides `#![no_std]`-compatible (requiring `alloc`) in-place
//! p-value adjustment:
//!
//! - **In-place API**: [`Method::adjust`] and [`Method::adjust_with_n`] operate
//!   on contiguous slices (`&mut [f64]`, `&mut [f32]`, `&mut Vec<T>`,
//!   `&mut [T; N]`); [`Method::adjust_iter`] and [`Method::adjust_iter_with_n`]
//!   accept any `IntoIterator<Item = &mut T>` where `T: Float`.
//! - **`NaN` handling**: `NaN` values are left untouched and excluded from
//!   adjustment. When `n` is omitted, it defaults to the number of **non-`NaN`**
//!   values (matching R's `n = length(p)` after filtering `!is.na(p)`).
//!
//! # Methods
//!
//! Methods shared with R's `stats::p.adjust` match its results:
//!
//! - [`Method::Bonferroni`] — Bonferroni FWER correction
//! - [`Method::Holm`] — Holm–Bonferroni step-down FWER correction
//! - [`Method::Hochberg`] — Hochberg step-up FWER correction
//! - [`Method::Hommel`] — Hommel closed-testing FWER correction (O(*n* log *n*)
//!   via Meijer, Krebs, & Goeman, 2019)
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
use alloc::vec::Vec;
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
    TwoStageBH(Alpha),
    /// Two-stage sharpened Benjamini–Krieger–Yekutieli FDR procedure
    /// (Definition 6 of Benjamini, Krieger, & Yekutieli, 2006; `statsmodels`'s
    /// `fdr_tsbky`) at nominal level [`Alpha`].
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
            Self::Holm => "holm",
            Self::Hochberg => "hochberg",
            Self::Hommel => "hommel",
            Self::Bonferroni => "bonferroni",
            Self::BenjaminiHochberg => "BH",
            Self::BenjaminiYekutieli => "BY",
            Self::QValue(_) => "qvalue",
            Self::TwoStageBH(_) => "tsbh",
            Self::TwoStageBKY(_) => "tsbky",
            #[cfg(feature = "std")]
            Self::Sidak => "sidak",
            #[cfg(feature = "std")]
            Self::HolmSidak => "holm-sidak",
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
            Self::None => Self::apply_none(p, explicit_n),
            Self::Bonferroni => self.apply_elementwise(p, explicit_n),
            #[cfg(feature = "std")]
            Self::Sidak => self.apply_elementwise(p, explicit_n),
            _ => self.apply_iter_by_sorting(p.iter_mut(), explicit_n),
        }
    }

    fn apply_none<T: Float>(p: &[T], explicit_n: Option<usize>) -> Result<(), Error> {
        let non_nan_len = validate_slice(p)?;
        resolve_n(explicit_n, non_nan_len)?;
        Ok(())
    }

    fn apply_elementwise<T: Float>(
        self,
        p: &mut [T],
        explicit_n: Option<usize>,
    ) -> Result<(), Error> {
        let non_nan_len = validate_slice(p)?;
        let n = resolve_n(explicit_n, non_nan_len)?;
        if n <= 1 || non_nan_len == 0 {
            return Ok(());
        }
        match self {
            Self::Bonferroni => algorithms::bonferroni(p, n, non_nan_len),
            #[cfg(feature = "std")]
            Self::Sidak => algorithms::sidak(p, n, non_nan_len),
            _ => unreachable!(),
        }
        Ok(())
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
            Self::None => Self::apply_iter_none(iter, explicit_n),
            Self::Bonferroni => self.apply_iter_elementwise(iter, explicit_n),
            #[cfg(feature = "std")]
            Self::Sidak => self.apply_iter_elementwise(iter, explicit_n),
            _ => self.apply_iter_by_sorting(iter, explicit_n),
        }
    }

    fn apply_iter_none<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
    where
        T: Float + 'a,
        I: Iterator<Item = &'a mut T>,
    {
        let non_nan_len = validate_iter(iter.map(|s| *s))?;
        resolve_n(explicit_n, non_nan_len)?;
        Ok(())
    }

    fn apply_iter_elementwise<'a, T, I>(
        self,
        iter: I,
        explicit_n: Option<usize>,
    ) -> Result<(), Error>
    where
        T: Float + 'a,
        I: Iterator<Item = &'a mut T>,
    {
        let mut slots = collect_iter(iter)?;
        let non_nan_len = slots.len();
        let n = resolve_n(explicit_n, non_nan_len)?;
        if n <= 1 || non_nan_len == 0 {
            return Ok(());
        }
        match self {
            Self::Bonferroni => algorithms::bonferroni_iter(&mut slots, n),
            #[cfg(feature = "std")]
            Self::Sidak => algorithms::sidak_iter(&mut slots, n),
            _ => unreachable!(),
        }
        Ok(())
    }

    fn apply_iter_by_sorting<'a, T, I>(
        self,
        iter: I,
        explicit_n: Option<usize>,
    ) -> Result<(), Error>
    where
        T: Float + 'a,
        I: Iterator<Item = &'a mut T>,
    {
        let mut slots = collect_iter(iter)?;
        let n = resolve_n(explicit_n, slots.len())?;
        if slots.is_empty() {
            return Ok(());
        }
        // Validated inputs lie in [0.0, 1.0], so `abs().to_bits()` preserves
        // numeric order (normalizing -0.0 to +0.0); ties always produce
        // identical adjusted p-values, making unstable sort exact.
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
        match self {
            Self::Holm => algorithms::holm(&mut slots, n),
            Self::Hochberg => algorithms::hochberg(&mut slots, n),
            Self::Hommel => algorithms::hommel(&mut slots, n),
            Self::BenjaminiHochberg => algorithms::benjamini_hochberg(&mut slots, n),
            Self::BenjaminiYekutieli => algorithms::benjamini_yekutieli(&mut slots, n),
            Self::QValue(pi0) => algorithms::qvalue(&mut slots, n, pi0),
            Self::TwoStageBH(alpha) => algorithms::two_stage_bh(&mut slots, n, alpha),
            Self::TwoStageBKY(alpha) => algorithms::two_stage_bky(&mut slots, n, alpha),
            #[cfg(feature = "std")]
            Self::HolmSidak => algorithms::holm_sidak(&mut slots, n),
            _ => unreachable!(),
        }
        Ok(())
    }
}

impl fmt::Display for Method {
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
    /// # Errors
    ///
    /// Returns [`Error::ParseMethod`] if `s` does not match any supported name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        #[cfg(feature = "std")]
        if s.eq_ignore_ascii_case("sidak") {
            return Ok(Self::Sidak);
        } else if s.eq_ignore_ascii_case("holm-sidak") || s.eq_ignore_ascii_case("holm_sidak") {
            return Ok(Self::HolmSidak);
        }

        if s.eq_ignore_ascii_case("holm") {
            Ok(Self::Holm)
        } else if s.eq_ignore_ascii_case("hochberg")
            || s.eq_ignore_ascii_case("simes-hochberg")
            || s.eq_ignore_ascii_case("simes_hochberg")
        {
            Ok(Self::Hochberg)
        } else if s.eq_ignore_ascii_case("hommel") {
            Ok(Self::Hommel)
        } else if s.eq_ignore_ascii_case("bonferroni") {
            Ok(Self::Bonferroni)
        } else if s.eq_ignore_ascii_case("bh")
            || s.eq_ignore_ascii_case("fdr")
            || s.eq_ignore_ascii_case("fdr_bh")
            || s.eq_ignore_ascii_case("fdr-bh")
            || s.eq_ignore_ascii_case("benjamini-hochberg")
            || s.eq_ignore_ascii_case("benjamini_hochberg")
        {
            Ok(Self::BenjaminiHochberg)
        } else if s.eq_ignore_ascii_case("by")
            || s.eq_ignore_ascii_case("fdr_by")
            || s.eq_ignore_ascii_case("fdr-by")
            || s.eq_ignore_ascii_case("benjamini-yekutieli")
            || s.eq_ignore_ascii_case("benjamini_yekutieli")
        {
            Ok(Self::BenjaminiYekutieli)
        } else if s.eq_ignore_ascii_case("qvalue")
            || s.eq_ignore_ascii_case("q-value")
            || s.eq_ignore_ascii_case("q_value")
            || s.eq_ignore_ascii_case("storey")
        {
            Ok(Self::QValue(Pi0::default()))
        } else if s.eq_ignore_ascii_case("tsbh")
            || s.eq_ignore_ascii_case("fdr_tsbh")
            || s.eq_ignore_ascii_case("fdr-tsbh")
            || s.eq_ignore_ascii_case("two-stage-bh")
            || s.eq_ignore_ascii_case("two_stage_bh")
        {
            Ok(Self::TwoStageBH(Alpha::default()))
        } else if s.eq_ignore_ascii_case("tsbky")
            || s.eq_ignore_ascii_case("fdr_tsbky")
            || s.eq_ignore_ascii_case("fdr-tsbky")
            || s.eq_ignore_ascii_case("fdr_twostage")
            || s.eq_ignore_ascii_case("two-stage-bky")
            || s.eq_ignore_ascii_case("two_stage_bky")
        {
            Ok(Self::TwoStageBKY(Alpha::default()))
        } else if s.eq_ignore_ascii_case("none") {
            Ok(Self::None)
        } else {
            Err(Error::ParseMethod {
                input: s.to_owned(),
            })
        }
    }
}

#[inline]
fn resolve_n(explicit_n: Option<usize>, non_nan_len: usize) -> Result<usize, Error> {
    match explicit_n {
        Some(n) if n < non_nan_len => Err(Error::InvalidCount {
            n,
            min_n: non_nan_len,
        }),
        Some(n) => Ok(n),
        None => Ok(non_nan_len),
    }
}

fn validate_slice<T: Float>(p: &[T]) -> Result<usize, Error> {
    // Fixed chunk size keeps the inner loop branchless (no early return) so
    // LLVM can auto-vectorize validation and non-NaN counting.
    const CHUNK: usize = 64;

    let mut non_nan_len = 0_usize;
    let chunks = p.chunks_exact(CHUNK);
    let remainder = chunks.remainder();

    for (chunk_idx, chunk) in chunks.enumerate() {
        let mut chunk_non_nan = 0_usize;
        let mut has_invalid = false;
        for &value in chunk {
            // Ordered comparisons return false for NaN, so `< 0.0` or `> 1.0`
            // flags exactly non-NaN out-of-range values (including ±inf).
            has_invalid |= value < T::ZERO;
            has_invalid |= value > T::ONE;
            chunk_non_nan += usize::from(!value.is_nan());
        }
        if has_invalid {
            // Cold path: rescan the failing chunk to report the first bad index.
            let base = chunk_idx * CHUNK;
            for (offset, &value) in chunk.iter().enumerate() {
                if value < T::ZERO || value > T::ONE {
                    return Err(Error::InvalidPValue {
                        index: base + offset,
                        value: value.into(),
                    });
                }
            }
            unreachable!();
        }
        non_nan_len += chunk_non_nan;
    }

    let base = p.len() - remainder.len();
    for (offset, &value) in remainder.iter().enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index: base + offset,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn validate_iter<T: Float, I: Iterator<Item = T>>(iter: I) -> Result<usize, Error> {
    let mut non_nan_len = 0_usize;
    for (index, value) in iter.enumerate() {
        if (T::ZERO..=T::ONE).contains(&value) {
            non_nan_len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
    }
    Ok(non_nan_len)
}

fn collect_iter<'a, T, I>(mut iter: I) -> Result<Vec<&'a mut T>, Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let cap = iter.size_hint().0;
    let mut slots: Vec<&'a mut T> = Vec::with_capacity(cap);
    let mut index = 0_usize;

    // Fast path: write directly into pre-allocated capacity without per-element
    // growth checks (handles slices, Vecs, arrays, and ExactSizeIterators).
    let mut len = 0_usize;
    let ptr = slots.as_mut_ptr();
    while len < cap {
        let Some(slot) = iter.next() else {
            break;
        };
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            // SAFETY: `len < cap <= slots.capacity()`, so `ptr.add(len)` is
            // in-bounds and properly aligned for `&mut T`. `&mut T` has no drop
            // glue, so returning early on error or panic before `set_len`
            // cannot leak resources.
            unsafe { ptr.add(len).write(slot) };
            len += 1;
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    // SAFETY: Elements `0..len` were initialized above and `len <= cap <= slots.capacity()`.
    unsafe { slots.set_len(len) };

    // Fallback for iterators yielding more items than `size_hint().0` (e.g. `filter`).
    for slot in iter {
        let value = *slot;
        if (T::ZERO..=T::ONE).contains(&value) {
            slots.push(slot);
        } else if !value.is_nan() {
            return Err(Error::InvalidPValue {
                index,
                value: value.into(),
            });
        }
        index += 1;
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::ToString;
    use alloc::vec;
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
    fn method_display_from_str_aliases_and_all() {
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

        for bad in ["", " ", " BH ", "unknown"] {
            let err: Error = bad.parse::<Method>().expect_err("should fail");
            assert_eq!(
                err,
                Error::ParseMethod {
                    input: bad.to_owned()
                }
            );
            assert_eq!(
                err.to_string(),
                format!("unknown p-value adjustment method: {bad:?}")
            );
            let _: &dyn core::error::Error = &err;
        }
    }

    #[test]
    fn unsorted_five_matches_r_all_methods() {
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
    fn explicit_n_greater_than_len_matches_r() {
        let p = [0.04, 0.001, 0.2, 0.01, 0.05];
        let n = 8;

        let cases: &[(Method, [f64; 5])] = &[
            (Method::Bonferroni, [0.32, 0.008, 1.0, 0.08, 0.4]),
            (Method::Holm, [0.24, 0.008, 0.8, 0.07, 0.25]),
            (Method::Hochberg, [0.24, 0.008, 0.8, 0.07, 0.25]),
            (Method::Hommel, [0.2, 0.008, 0.8, 0.07, 0.25]),
            (Method::BH, [0.1, 0.008, 0.32, 0.04, 0.1]),
            (
                Method::BY,
                [
                    0.271_785_714_285_714_3,
                    0.021_742_857_142_857_144,
                    0.869_714_285_714_285_8,
                    0.108_714_285_714_285_72,
                    0.271_785_714_285_714_3,
                ],
            ),
            (Method::None, p),
        ];

        for &(method, expected) in cases {
            let mut buf = p;
            method.adjust_with_n(&mut buf, n).expect("n >= p.len()");
            assert_approx_eq(&buf, &expected, 1e-15, method.as_str());

            let mut via_iter = p;
            method
                .adjust_iter_with_n(&mut via_iter, n)
                .expect("n >= p.len()");
            assert_approx_eq(&via_iter, &expected, 1e-15, method.as_str());
        }
    }

    #[test]
    fn nan_preservation_and_default_n_matches_r() {
        let p = [0.04, f64::NAN, 0.001, 0.2, f64::NAN, 0.01];

        let default_cases: &[(Method, [f64; 6])] = &[
            (
                Method::Bonferroni,
                [0.16, f64::NAN, 0.004, 0.8, f64::NAN, 0.04],
            ),
            (Method::Holm, [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03]),
            (
                Method::Hochberg,
                [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03],
            ),
            (Method::Hommel, [0.08, f64::NAN, 0.004, 0.2, f64::NAN, 0.03]),
            (
                Method::BH,
                [
                    0.053_333_333_333_333_33,
                    f64::NAN,
                    0.004,
                    0.2,
                    f64::NAN,
                    0.02,
                ],
            ),
            (
                Method::BY,
                [
                    0.111_111_111_111_111_13,
                    f64::NAN,
                    0.008_333_333_333_333_335,
                    0.416_666_666_666_666_74,
                    f64::NAN,
                    0.041_666_666_666_666_67,
                ],
            ),
            (Method::None, p),
        ];

        for &(method, expected) in default_cases {
            let got = adjusted(&p, method).expect("valid p-values");
            assert_approx_eq(&got, &expected, 1e-15, method.as_str());
        }

        let n6_cases: &[(Method, [f64; 6])] = &[
            (
                Method::Bonferroni,
                [0.24, f64::NAN, 0.006, 1.0, f64::NAN, 0.06],
            ),
            (Method::Holm, [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05]),
            (
                Method::Hochberg,
                [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05],
            ),
            (Method::Hommel, [0.16, f64::NAN, 0.006, 0.6, f64::NAN, 0.05]),
            (Method::BH, [0.08, f64::NAN, 0.006, 0.3, f64::NAN, 0.03]),
            (
                Method::BY,
                [0.196, f64::NAN, 0.014_7, 0.735, f64::NAN, 0.073_5],
            ),
            (Method::None, p),
        ];

        for &(method, expected) in n6_cases {
            let got = adjusted_with_n(&p, method, 6).expect("n >= non_nan_len");
            assert_approx_eq(&got, &expected, 1e-15, method.as_str());
        }

        // Explicit n == non_nan_len (< slice len) must succeed.
        assert!(adjusted_with_n(&p, Method::BH, 4).is_ok());
    }

    #[test]
    fn edge_cases_empty_single_boundary_and_all_nan() {
        for &method in Method::ALL {
            assert_eq!(adjusted(&[], method).expect("empty"), Vec::<f64>::new());
            assert_eq!(
                adjusted_with_n(&[], method, 0).expect("n=0"),
                Vec::<f64>::new()
            );
            assert_eq!(
                adjusted_with_n(&[], method, 5).expect("n=5"),
                Vec::<f64>::new()
            );

            let expected_single = match method {
                Method::TwoStageBKY(a) => (1.0 + a.get()) * 0.05,
                _ => 0.05,
            };
            assert_approx_eq(
                &adjusted(&[0.05], method).expect("single"),
                &[expected_single],
                1e-15,
                method.as_str(),
            );
            assert_eq!(adjusted(&[0.0], method).expect("zero"), vec![0.0]);
            assert_eq!(adjusted(&[-0.0], method).expect("neg zero"), vec![-0.0]);
            assert_eq!(adjusted(&[1.0], method).expect("one"), vec![1.0]);

            let all_nan = [f64::NAN, f64::NAN];
            let got = adjusted(&all_nan, method).expect("all nan");
            assert_eq!(got.len(), 2);
            assert!(got.iter().all(|x| x.is_nan()));
            let got_n = adjusted_with_n(&all_nan, method, 5).expect("n=5 >= 0");
            assert!(got_n.iter().all(|x| x.is_nan()));

            let one_valid = [f64::NAN, 0.25, f64::NAN];
            let got_one = adjusted(&one_valid, method).expect("one valid");
            assert!(got_one[0].is_nan());
            let expected_one = match method {
                Method::TwoStageBKY(a) => (1.0 + a.get()) * 0.25,
                _ => 0.25,
            };
            assert!(
                (got_one[1] - expected_one).abs() <= 1e-15,
                "method={method} got {}",
                got_one[1]
            );
            assert!(got_one[2].is_nan());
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
            let got = adjusted(&boundary, method).expect("all boundary values valid");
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
    fn invalid_p_values_and_count_errors_are_atomic() {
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
                let mut single = [bad];
                assert_eq!(
                    method.adjust(&mut single),
                    Err(Error::InvalidPValue {
                        index: 0,
                        value: bad
                    })
                );
                assert_eq!(single[0].to_bits(), bad.to_bits());

                let mut buf = [0.01, f64::NAN, bad, 0.2];
                assert_eq!(
                    method.adjust(&mut buf),
                    Err(Error::InvalidPValue {
                        index: 2,
                        value: bad
                    })
                );
                assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
                assert!(buf[1].is_nan());
                assert_eq!(buf[2].to_bits(), bad.to_bits());
                assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());
            }
        }

        let err = Method::BH.adjust(&mut [0.1, 1.5]).expect_err("p > 1");
        assert_eq!(
            err.to_string(),
            "p-value at index 1 (1.5) must be in [0.0, 1.0]"
        );
        let _: &dyn core::error::Error = &err;

        // Invalid count leaves slice untouched.
        let mut buf = [0.01, f64::NAN, 0.04, 0.2];
        let count_err = Method::Bonferroni
            .adjust_with_n(&mut buf, 2)
            .expect_err("n < non_nan_len");
        assert_eq!(count_err, Error::InvalidCount { n: 2, min_n: 3 });
        assert_eq!(
            count_err.to_string(),
            "comparison count (2) must be at least the number of non-NaN p-values (3)"
        );
        let _: &dyn core::error::Error = &count_err;
        assert_eq!(buf[0].to_bits(), 0.01_f64.to_bits());
        assert!(buf[1].is_nan());
        assert_eq!(buf[2].to_bits(), 0.04_f64.to_bits());
        assert_eq!(buf[3].to_bits(), 0.2_f64.to_bits());

        // Precedence: InvalidPValue wins over InvalidCount, earliest index wins.
        let mut both_bad = [0.1, 0.2, 1.5, 0.4];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut both_bad, 1),
                Err(Error::InvalidPValue {
                    index: 2,
                    value: 1.5
                })
            );
            assert_eq!(
                both_bad.map(f64::to_bits),
                [0.1_f64, 0.2, 1.5, 0.4].map(f64::to_bits)
            );
        }

        // n == 0 fails for non-empty valid input.
        let mut single = [0.5_f64];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(single[0].to_bits(), 0.5_f64.to_bits());
        }

        // Late failure leaves preceding 499 elements unmodified.
        let mut late_bad = vec![0.01_f64; 500];
        late_bad[499] = 1.0 + f64::EPSILON;
        let snapshot = late_bad.clone();
        for &method in Method::ALL {
            assert_eq!(
                method.adjust(&mut late_bad),
                Err(Error::InvalidPValue {
                    index: 499,
                    value: 1.0 + f64::EPSILON
                })
            );
            assert_eq!(late_bad, snapshot);
        }
    }

    #[test]
    fn diverse_iterator_adapters_adjust_in_place() {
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

        for &method in Method::ALL {
            method
                .adjust_iter(core::iter::empty::<&mut f64>())
                .expect("empty iter");
            let mut single = 0.05_f64;
            method
                .adjust_iter(core::iter::once(&mut single))
                .expect("once iter");
            let expected_single = match method {
                Method::TwoStageBKY(a) => (1.0 + a.get()) * 0.05,
                _ => 0.05,
            };
            assert!((single - expected_single).abs() <= 1e-15);
        }

        // Subslice, strided, filtered (`size_hint().0 == 0`), and flattened.
        let mut arr = [0.99_f64, 0.04, 0.001, 0.2, 0.88];
        Method::Bonferroni
            .adjust(&mut arr[1..4])
            .expect("valid subslice");
        assert_eq!(arr[0].to_bits(), 0.99_f64.to_bits());
        assert_approx_eq(&arr[1..4], &[0.12, 0.003, 0.6], 1e-15, "subslice");
        assert_eq!(arr[4].to_bits(), 0.88_f64.to_bits());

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

        let mut flags_and_p = [(true, 0.01), (false, 2.5), (true, 0.04)];
        Method::Bonferroni
            .adjust_iter(
                flags_and_p
                    .iter_mut()
                    .filter(|(keep, _)| *keep)
                    .map(|(_, p)| p),
            )
            .expect("filtered skips invalid untagged entry");
        assert_approx_eq(
            &[flags_and_p[0].1, flags_and_p[2].1],
            &[0.02, 0.08],
            1e-15,
            "filtered",
        );
        assert_eq!(flags_and_p[1].1.to_bits(), 2.5_f64.to_bits());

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
        fn method_none_preserves_exact_bits(
            p in pvalues_with_nans(40),
            extra_n in 0_usize..=10,
        ) {
            let non_nan_len = p.iter().filter(|x| !x.is_nan()).count();
            let got = adjusted_with_n(&p, Method::None, non_nan_len + extra_n).expect("valid");
            for (i, (&raw, &out)) in p.iter().zip(got.iter()).enumerate() {
                prop_assert_eq!(raw.to_bits(), out.to_bits(), "bit diff at {}", i);
            }
        }

        #[test]
        fn invalid_p_values_fail_atomically(
            prefix in pvalues_with_nans(16),
            bad in prop_oneof![
                -1e6_f64..=-1e-15_f64,
                (1.0 + f64::EPSILON)..=1e6_f64,
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
            ],
            suffix in pvalues_with_nans(16),
        ) {
            let bad_index = prefix.len();
            let mut input = prefix;
            input.push(bad);
            input.extend(suffix);
            let snapshot = input.clone();

            for &method in Method::ALL {
                let err = method.adjust(&mut input).expect_err("must reject invalid p-value");
                prop_assert_eq!(err, Error::InvalidPValue { index: bad_index, value: bad });
                for (i, (&got, &orig)) in input.iter().zip(snapshot.iter()).enumerate() {
                    prop_assert_eq!(got.to_bits(), orig.to_bits(), "mutated index {}", i);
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
        fn f32_matches_f64_within_precision(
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
                    if w.is_nan() {
                        prop_assert!(g.is_nan(), "method={method} idx={i}: expected NaN");
                    } else {
                        let diff = (f64::from(g) - w).abs();
                        let tol = 1e-6_f64.max(w * 1e-5);
                        prop_assert!(
                            diff <= tol,
                            "method={method} idx={i}: got {g:?}, want {w:?}, diff {diff:.3e}"
                        );
                        prop_assert!((0.0_f32..=1.0_f32).contains(&g));
                    }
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
            2 => Just(f32::NAN),
        ];
        prop::collection::vec(elem, 0..=max_len)
    }

    #[test]
    fn f32_validation_and_iterators_work_in_place() {
        struct PValue32 {
            p: f32,
        }

        let mut values = [
            PValue32 { p: 0.04 },
            PValue32 { p: f32::NAN },
            PValue32 { p: 0.001 },
            PValue32 { p: 0.2 },
            PValue32 { p: 0.01 },
        ];
        Method::BH
            .adjust_iter(values.iter_mut().map(|v| &mut v.p))
            .expect("valid f32");
        assert!((values[0].p - 0.053_333_335_f32).abs() <= f32::EPSILON);
        assert!(values[1].p.is_nan());
        assert!((values[2].p - 0.004_f32).abs() <= f32::EPSILON);
        assert!((values[3].p - 0.2_f32).abs() <= f32::EPSILON);
        assert!((values[4].p - 0.02_f32).abs() <= f32::EPSILON);

        // Invalid f32 values fail atomically with lossless f64 value in Error.
        for bad in [
            -1e-7_f32,
            1.0_f32 + f32::EPSILON,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut buf = [0.01_f32, f32::NAN, bad, 0.2_f32];
            for &method in Method::ALL {
                let err = method.adjust(&mut buf).expect_err("invalid f32");
                assert_eq!(
                    err,
                    Error::InvalidPValue {
                        index: 2,
                        value: f64::from(bad),
                    }
                );
                assert_eq!(buf[0].to_bits(), 0.01_f32.to_bits());
                assert!(buf[1].is_nan());
                assert_eq!(buf[2].to_bits(), bad.to_bits());
                assert_eq!(buf[3].to_bits(), 0.2_f32.to_bits());
            }
        }

        // Empty f32 iterator and invalid n.
        for &method in Method::ALL {
            method
                .adjust_iter(core::iter::empty::<&mut f32>())
                .expect("empty f32 iter");
            let mut single = [0.5_f32];
            assert_eq!(
                method.adjust_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(single[0].to_bits(), 0.5_f32.to_bits());
        }
    }

    #[test]
    fn slice_rejects_invalid_values_atomically() {
        for bad_idx in [0_usize, 63, 64, 65, 130] {
            let mut buf = vec![0.01_f64; 140];
            buf[10] = f64::NAN;
            buf[bad_idx] = 1.5;
            let snapshot = buf.clone();

            for &method in Method::ALL {
                assert_eq!(
                    method.adjust(&mut buf),
                    Err(Error::InvalidPValue {
                        index: bad_idx,
                        value: 1.5
                    })
                );
                assert_eq!(
                    method.adjust_iter(&mut buf),
                    Err(Error::InvalidPValue {
                        index: bad_idx,
                        value: 1.5
                    })
                );
                for (g, orig) in buf.iter().zip(&snapshot) {
                    assert_eq!(g.to_bits(), orig.to_bits());
                }
            }
        }

        let mut single = [0.5_f64];
        for &method in Method::ALL {
            assert_eq!(
                method.adjust_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(
                method.adjust_iter_with_n(&mut single, 0),
                Err(Error::InvalidCount { n: 0, min_n: 1 })
            );
            assert_eq!(single[0].to_bits(), 0.5_f64.to_bits());
        }
    }

    #[test]
    fn qvalue_parameter_validation_and_single_element_fixed_pi0() {
        for bad_lambda in [-0.1, 1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = Pi0::lambda(bad_lambda).expect_err("invalid lambda");
            assert!(matches!(err, Error::InvalidLambda { .. }));
        }

        for bad_pi0 in [0.0, -0.5, 1.0 + f64::EPSILON, f64::NAN, f64::INFINITY] {
            let err = Pi0::fixed(bad_pi0).expect_err("invalid pi0");
            assert!(matches!(err, Error::InvalidPi0 { .. }));
        }

        // -0.0 and +0.0 normalize to equal Pi0 values.
        assert_eq!(
            Pi0::lambda(-0.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid")
        );
        assert_eq!(Pi0::default(), Pi0::bootstrap());

        // Fixed pi0 still scales when n == 1.
        let fixed_half = Pi0::fixed(0.5).expect("valid");
        let mut single = [0.2_f64];
        Method::QValue(fixed_half)
            .adjust(&mut single)
            .expect("valid");
        assert!((single[0] - 0.1).abs() <= 1e-15);

        let mut single_iter = [0.2_f64];
        Method::QValue(fixed_half)
            .adjust_iter(single_iter.iter_mut())
            .expect("valid iter");
        assert_eq!(single[0].to_bits(), single_iter[0].to_bits());

        // Pi0::lambda(0.0) always yields pi0 = 1.0 (identical to BH).
        let mut q_zero_lam = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        let mut bh = q_zero_lam;
        Method::QValue(Pi0::lambda(0.0).expect("valid"))
            .adjust(&mut q_zero_lam)
            .expect("valid");
        Method::BH.adjust(&mut bh).expect("valid");
        for (a, b) in q_zero_lam.iter().zip(&bh) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn alpha_validation_and_ordering() {
        for bad in [
            0.0,
            -0.05,
            1.0,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let err = Alpha::new(bad).expect_err("invalid alpha");
            assert!(matches!(err, Error::InvalidAlpha { .. }));
        }

        let a1 = Alpha::try_from(0.01).expect("valid");
        let a5 = Alpha::default();
        assert_eq!(a5, Alpha::DEFAULT);
        assert_eq!(a5.get().to_bits(), 0.05_f64.to_bits());
        assert_eq!(f64::from(a5).to_bits(), 0.05_f64.to_bits());
        assert_eq!(a5.to_string(), "0.05");
        assert!(Alpha::try_from(1.0).is_err());
        assert!(a1 < a5);
    }
}
