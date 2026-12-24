use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

use crate::{Error, Float};

use super::{apply_sorted_iter, clamp_one, min_non_nan};

/// Validated nominal FDR significance level `alpha` in `(0.0, 1.0)` used by
/// two-stage adaptive FDR procedures ([`Method::TwoStageBH`](crate::Method::TwoStageBH)
/// and [`Method::TwoStageBKY`](crate::Method::TwoStageBKY)).
///
/// Defaults to `0.05` ([`Alpha::DEFAULT`]).
///
/// # Examples
///
/// ```
/// use padjust::{Alpha, Method};
///
/// # fn main() -> Result<(), padjust::Error> {
/// let alpha = Alpha::new(0.05)?;
/// assert_eq!(alpha.get(), 0.05);
/// assert_eq!(f64::from(alpha), 0.05);
///
/// let mut p = [0.001_f64, 0.01, 0.04, 0.2];
/// Method::TwoStageBKY(alpha).adjust(&mut p)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Alpha(f64);

impl Alpha {
    /// Default nominal significance level (`0.05`).
    pub const DEFAULT: Self = Self(0.05);

    /// Creates a validated significance level in `(0.0, 1.0)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidAlpha`] if `alpha` is `NaN` or outside
    /// `(0.0, 1.0)`.
    #[inline]
    pub fn new(alpha: f64) -> Result<Self, Error> {
        if alpha > 0.0 && alpha < 1.0 {
            Ok(Self(alpha))
        } else {
            Err(Error::InvalidAlpha { value: alpha })
        }
    }

    /// Returns the underlying `f64` value in `(0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Default for Alpha {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for Alpha {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl From<Alpha> for f64 {
    #[inline]
    fn from(alpha: Alpha) -> Self {
        alpha.0
    }
}

impl TryFrom<f64> for Alpha {
    type Error = Error;

    #[inline]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl PartialEq for Alpha {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Alpha {}

impl PartialOrd for Alpha {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Alpha {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for Alpha {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// Shared two-stage linear step-up FDR core (Benjamini, Krieger, & Yekutieli,
/// 2006; matches `statsmodels.stats.multitest.fdrcorrection_twostage` with
/// `iter = False`).
fn two_stage_impl<T: Float>(slots: &mut [&mut T], n: usize, alpha: Alpha, bky: bool) {
    let a = alpha.get();
    let fact = if bky { 1.0 + a } else { 1.0 };
    let alpha_prime = a / fact;

    let nf = n as f64;
    let first_stage_rejections = slots
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, slot)| {
            let rank = i + 1;
            let p: f64 = (**slot).into();
            (p <= (rank as f64 / nf) * alpha_prime).then_some(rank)
        })
        .unwrap_or(0);

    let scale = if (1..n).contains(&first_stage_rejections) {
        (n - first_stage_rejections) as f64 / nf
    } else {
        1.0
    };
    let mut running_min = 1.0_f64;
    for (i, slot) in slots.iter_mut().enumerate().rev() {
        let p: f64 = (**slot).into();
        let fraction = (i + 1) as f64 / nf;
        running_min = min_non_nan(running_min, p / fraction);
        // Preserve the multiplication order of statsmodels' fdrcorrection_twostage.
        let adjusted = clamp_one((running_min * scale) * fact);
        **slot = T::from_f64(adjusted);
    }
}

pub(crate) fn two_stage_bh<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    alpha: Alpha,
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |slots, n| {
        two_stage_impl(slots, n, alpha, false);
    })
}

pub(crate) fn two_stage_bky<'a, T, I>(
    iter: I,
    explicit_n: Option<usize>,
    alpha: Alpha,
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |slots, n| {
        two_stage_impl(slots, n, alpha, true);
    })
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn alpha_rejects_out_of_range_values() {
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
        assert!(Alpha::try_from(1.0).is_err());
    }

    #[test]
    fn alpha_conversions_display_and_ordering() {
        let a1 = Alpha::try_from(0.01).expect("valid");
        let a5 = Alpha::default();
        assert_eq!(a5, Alpha::DEFAULT);
        assert_eq!(a5.get().to_bits(), 0.05_f64.to_bits());
        assert_eq!(f64::from(a5).to_bits(), 0.05_f64.to_bits());
        assert_eq!(a5.to_string(), "0.05");
        assert!(a1 < a5);
    }

    #[test]
    fn two_stage_bh_scales_by_estimated_null_proportion() {
        // n = 5, alpha = 0.05: BH = [0.0625, 0.005, 0.2, 0.025, 0.0625], r1 = 2, m0/n = 0.6.
        let mut p = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        two_stage_bh(p.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        let want = [0.0375, 0.003, 0.12, 0.015, 0.0375];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn two_stage_bky_scales_by_null_proportion_and_one_plus_alpha() {
        // n = 5, alpha = 0.05: r1 = 2, factor = 0.6 * 1.05 = 0.63.
        let mut p = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        two_stage_bky(p.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        let want = [0.039_375, 0.003_15, 0.126, 0.015_75, 0.039_375];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn two_stage_keeps_unit_null_ratio_when_no_first_stage_rejections() {
        // r1 = 0: TSBH equals BH ([0.6, 0.6, 0.6]); TSBKY scales by 1 + alpha = 1.05 ([0.63; 3]).
        let mut bh = [0.2_f64, 0.4, 0.6];
        two_stage_bh(bh.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        for (g, w) in bh.iter().zip([0.6, 0.6, 0.6]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut bky = [0.2_f64, 0.4, 0.6];
        two_stage_bky(bky.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        for (g, w) in bky.iter().zip([0.63, 0.63, 0.63]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn two_stage_keeps_unit_null_ratio_when_all_first_stage_rejected() {
        // r1 = n = 3: TSBH equals BH ([0.003; 3]); TSBKY scales by 1.05 ([0.00315; 3]).
        let mut bh = [0.001_f64, 0.002, 0.003];
        two_stage_bh(bh.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        for (g, w) in bh.iter().zip([0.003, 0.003, 0.003]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut bky = [0.001_f64, 0.002, 0.003];
        two_stage_bky(bky.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        for (g, w) in bky.iter().zip([0.003_15, 0.003_15, 0.003_15]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn two_stage_bh_matches_statsmodels_rejection_boundary() {
        // 7 copies of 0.035 + 3 copies of 0.1 at alpha = 0.05 -> r1 = 0.
        // Matching statsmodels `p / (rank / n)` yields 0.05000000000000001 (> 0.05), so 0 rejected.
        let mut p = [
            0.035_f64, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.1, 0.1, 0.1,
        ];
        two_stage_bh(p.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&x| x <= 0.05).count(), 0);
        for &g in &p[..7] {
            assert_eq!(g.to_bits(), 0.050_000_000_000_000_01_f64.to_bits());
        }
        for &g in &p[7..] {
            assert_eq!(g.to_bits(), 0.1_f64.to_bits());
        }
    }

    #[test]
    fn two_stage_bky_matches_statsmodels_rejection_boundary() {
        // 21 copies of 0.04 + 4 copies of 0.1 at alpha = 0.05 -> r1 = 0.
        // Matching statsmodels `(p / (rank / n)) * 1.05` yields 0.05000000000000001 (> 0.05), so 0 rejected.
        let mut p = [0.04_f64; 25];
        p[21..].fill(0.1);
        two_stage_bky(p.iter_mut(), None, Alpha::DEFAULT).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&x| x <= 0.05).count(), 0);
        for &g in &p[..21] {
            assert_eq!(g.to_bits(), 0.050_000_000_000_000_01_f64.to_bits());
        }
        for &g in &p[21..] {
            assert_eq!(g.to_bits(), 0.105_000_000_000_000_01_f64.to_bits());
        }
    }

    #[test]
    fn two_stage_f32_rounds_only_after_final_scaling() {
        // n = 6, alpha = 0.05: r1 = 1, m0/n = 5/6; BH = 0.006 -> TSBH = 0.005, TSBKY = 0.00525.
        let mut p_bh = [0.001_f32];
        two_stage_bh(p_bh.iter_mut(), Some(6), Alpha::DEFAULT).expect("valid f32");
        assert_eq!(p_bh[0].to_bits(), 0.005_000_000_4_f32.to_bits());

        let mut p_bky = [0.001_f32];
        two_stage_bky(p_bky.iter_mut(), Some(6), Alpha::DEFAULT).expect("valid f32");
        assert_eq!(p_bky[0].to_bits(), 0.005_250_000_4_f32.to_bits());
    }
}
