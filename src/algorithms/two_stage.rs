use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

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

    // Stage 1: standard BH step-up at level `alpha_prime` to count rejections
    // `r1`. Match `statsmodels`'s `fdrcorrection` / `fdrcorrection_twostage`:
    // compare raw p-values against `(rank / n) * alpha_prime` in `f64`, and
    // compute BH values as `min(1, cummin_rev(p / (rank / n)))`.
    let lp = slots.len();
    let nf = T::from_usize(n);
    let nf64 = n as f64;
    let mut running_min = T::ONE;
    let mut r1 = 0_usize;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        let rank_usize = lp - step;
        let raw_p = **slot;
        let ecdffactor_f64 = (rank_usize as f64) / nf64;
        if r1 == 0 && raw_p.into() <= ecdffactor_f64 * alpha_prime {
            r1 = rank_usize;
        }
        let ecdffactor = T::from_usize(rank_usize) / nf;
        running_min = min_non_nan(running_min, raw_p / ecdffactor);
        **slot = running_min;
    }

    // Stage 2: scale BH adjusted values by `(n - r1) / n` (if 0 < r1 < n) and
    // then separately by `1 + alpha` for BKY (matching statsmodels's sequential
    // multiplication order), clamping to 1.0.
    let m0_ratio = (r1 > 0 && r1 < n).then(|| T::from_f64(((n - r1) as f64) / nf64));
    let bky_fact = bky.then(|| T::from_f64(fact));

    if m0_ratio.is_some() || bky_fact.is_some() {
        for slot in slots.iter_mut() {
            let mut val = **slot;
            if let Some(ratio) = m0_ratio {
                val = val * ratio;
            }
            if let Some(f) = bky_fact {
                val = min_non_nan(T::ONE, val * f);
            }
            **slot = val;
        }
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
    use alloc::vec::Vec;

    use super::*;

    fn run(input: &[f64], n: usize, alpha: f64, bky: bool) -> Vec<f64> {
        let mut buf = input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
        let a = Alpha::new(alpha).expect("valid alpha");
        two_stage_impl(&mut slots, n, a, bky);
        buf
    }

    #[test]
    fn matches_analytical_two_stage_bh_and_bky() {
        // 5 tests, alpha = 0.05:
        // BH values: [0.005, 0.025, 0.0625, 0.0625, 0.2]
        // Stage 1 BH (alpha' = 0.05): r1 = 2, m0 = 3, scale = 3/5 = 0.6
        // Stage 1 BKY (alpha' = 0.05/1.05 = 0.047619): r1 = 2, m0 = 3, scale = 1.05 * 3/5 = 0.63
        let p = [0.04, 0.001, 0.2, 0.01, 0.05];
        let bh = [0.0625, 0.005, 0.2, 0.025, 0.0625];

        let tsbh = run(&p, 5, 0.05, false);
        for (g, b) in tsbh.iter().zip(bh) {
            assert!(
                (g - 0.6 * b).abs() <= 1e-15,
                "tsbh got {g}, want {}",
                0.6 * b
            );
        }

        let tsbky = run(&p, 5, 0.05, true);
        for (g, b) in tsbky.iter().zip(bh) {
            assert!(
                (g - 0.63 * b).abs() <= 1e-15,
                "tsbky got {g}, want {}",
                0.63 * b
            );
        }

        // r1 == 0 case: scale is 1.0 for tsbh and (1 + alpha) for tsbky.
        let none_sig = [0.2, 0.4, 0.6];
        let bh_none = [0.6, 0.6, 0.6];
        let tsbh_none = run(&none_sig, 3, 0.05, false);
        let tsbky_none = run(&none_sig, 3, 0.05, true);
        for i in 0..3 {
            assert!((tsbh_none[i] - bh_none[i]).abs() <= 1e-15);
            assert!((tsbky_none[i] - 1.05 * bh_none[i]).abs() <= 1e-15);
        }

        // r1 == n case: scale is 1.0 for tsbh and (1 + alpha) for tsbky.
        let all_sig = [0.001, 0.002, 0.003];
        let bh_all = [0.003, 0.003, 0.003];
        let tsbh_all = run(&all_sig, 3, 0.05, false);
        let tsbky_all = run(&all_sig, 3, 0.05, true);
        for i in 0..3 {
            assert!((tsbh_all[i] - bh_all[i]).abs() <= 1e-15);
            assert!((tsbky_all[i] - 1.05 * bh_all[i]).abs() <= 1e-15);
        }

        // Boundary cases matching statsmodels 0.15.0 exact rejection decisions at alpha = 0.05:
        // 1) TSBH: 7 copies of 0.035 + 3 copies of 0.1 -> r1 = 0, adjusted > 0.05 (0 significant).
        let boundary_bh = [
            0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.1, 0.1, 0.1,
        ];
        let tsbh_b = run(&boundary_bh, 10, 0.05, false);
        assert_eq!(tsbh_b.iter().filter(|&&x| x <= 0.05).count(), 0);
        for &g in &tsbh_b[..7] {
            assert_eq!(g.to_bits(), (0.035_f64 / (7.0 / 10.0)).to_bits());
        }
        for &g in &tsbh_b[7..] {
            assert_eq!(g.to_bits(), 0.1_f64.to_bits());
        }

        // 2) TSBKY: 21 copies of 0.04 + 4 copies of 0.1 -> r1 = 0, adjusted > 0.05 (0 significant).
        let mut boundary_bky = [0.04_f64; 25];
        boundary_bky[21..].fill(0.1);
        let tsbky_b = run(&boundary_bky, 25, 0.05, true);
        assert_eq!(tsbky_b.iter().filter(|&&x| x <= 0.05).count(), 0);
        let want_bky_head = (0.04_f64 / (21.0 / 25.0)) * 1.05;
        for &g in &tsbky_b[..21] {
            assert_eq!(g.to_bits(), want_bky_head.to_bits());
        }
        for &g in &tsbky_b[21..] {
            assert_eq!(g.to_bits(), (0.1_f64 * 1.05).to_bits());
        }
    }
}
