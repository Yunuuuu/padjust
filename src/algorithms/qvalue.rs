use core::hash::{Hash, Hasher};
use core::mem;

use crate::{Error, Float};

use super::benjamini_hochberg::benjamini_hochberg_impl;
use super::{apply_sorted_iter, min_non_nan};

/// Validated estimator for the proportion of true null hypotheses `pi0` used
/// by [`Method::QValue`](crate::Method::QValue).
///
/// Constructors validate their arguments up front so every `Pi0` value is
/// guaranteed valid. If a data-driven estimate is nonpositive, the adjustment
/// falls back to [`Method::BH`](crate::Method::BH).
///
/// # Examples
///
/// ```
/// use padjust::{Method, Pi0};
///
/// # fn main() -> Result<(), padjust::Error> {
/// let mut p = [0.001_f64, 0.01, 0.04, 0.8];
/// Method::QValue(Pi0::lambda(0.5)?).adjust(&mut p)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Pi0(Pi0Kind);

#[derive(Debug, Clone, Copy)]
enum Pi0Kind {
    Bootstrap,
    Smoother,
    Lambda(f64),
    Fixed(f64),
}

impl Pi0 {
    /// Deterministic analytical MSE bootstrap over `lambda = 0.05, 0.10, ..., 0.95`
    /// (Storey, Taylor, & Siegmund, 2004; matches Bioconductor `qvalue`
    /// `pi0.method = "bootstrap"`).
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn bootstrap() -> Self {
        Self(Pi0Kind::Bootstrap)
    }

    /// Natural cubic smoothing spline (`df = 3`) over
    /// `lambda = 0.05, 0.10, ..., 0.95` evaluated at `0.95` (Storey &
    /// Tibshirani, 2003; matches Bioconductor `qvalue` `pi0.method = "smoother"`).
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn smoother() -> Self {
        Self(Pi0Kind::Smoother)
    }

    /// Creates a fixed-threshold estimator with `lambda` in `[0.0, 1.0)`
    /// (Storey, 2002): `pi0 = min(1, #{p >= lambda} / (n * (1 - lambda)))`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLambda`] if `lambda` is `NaN` or outside
    /// `[0.0, 1.0)`.
    #[inline]
    pub fn lambda(lambda: f64) -> Result<Self, Error> {
        if (0.0..1.0).contains(&lambda) {
            // Normalize -0.0 to +0.0 so PartialEq, Eq, and Hash match bit equality.
            let normalized = if lambda == 0.0 { 0.0 } else { lambda };
            Ok(Self(Pi0Kind::Lambda(normalized)))
        } else {
            Err(Error::InvalidLambda { value: lambda })
        }
    }

    /// Creates a fixed estimator using a user-supplied `pi0` in `(0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPi0`] if `pi0` is `NaN` or outside `(0.0, 1.0]`.
    #[inline]
    pub fn fixed(pi0: f64) -> Result<Self, Error> {
        if pi0 > 0.0 && pi0 <= 1.0 {
            Ok(Self(Pi0Kind::Fixed(pi0)))
        } else {
            Err(Error::InvalidPi0 { value: pi0 })
        }
    }
}

impl Default for Pi0 {
    #[inline]
    fn default() -> Self {
        Self::bootstrap()
    }
}

impl PartialEq for Pi0 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self.0, other.0) {
            (Pi0Kind::Bootstrap, Pi0Kind::Bootstrap) | (Pi0Kind::Smoother, Pi0Kind::Smoother) => {
                true
            }
            (Pi0Kind::Lambda(a), Pi0Kind::Lambda(b)) | (Pi0Kind::Fixed(a), Pi0Kind::Fixed(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }
}

impl Eq for Pi0 {}

impl Hash for Pi0 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        mem::discriminant(&self.0).hash(state);
        match self.0 {
            Pi0Kind::Bootstrap | Pi0Kind::Smoother => {}
            Pi0Kind::Lambda(v) | Pi0Kind::Fixed(v) => v.to_bits().hash(state),
        }
    }
}

/// Default 19-point tuning grid matching R's `seq(0.05, 0.95, 0.05)` bit-for-bit
/// (`0.05 + i * 0.05` for `i = 0..18`, with the endpoint exact at `0.95`).
const LAMBDA_GRID: [f64; 19] = {
    let mut grid = [0.0; 19];
    let mut i = 0;
    while i < 18 {
        grid[i] = 0.05 + (i as f64) * 0.05;
        i += 1;
    }
    grid[18] = 0.95;
    grid
};

/// Exact linear smoother weights evaluating R's
/// `predict(smooth.spline(seq(0.05, 0.95, 0.05), pi0, df = 3), x = 0.95)$y`.
///
/// For a fixed grid and fixed degrees of freedom, a natural cubic smoothing
/// spline is a linear functional of `pi0`, matching R's `smooth.spline` to
/// ~1e-15 in O(1) time without a spline solver.
const SMOOTHER_WEIGHTS: [f64; 19] = [
    -2.482_571_588_885_845_3e-3,
    -6.518_909_506_574_094e-3,
    -1.052_686_823_094_284_5e-2,
    -1.442_952_517_081_677e-2,
    -1.806_634_217_961_626_5e-2,
    -2.116_232_731_291_522_3e-2,
    -2.329_946_314_850_242e-2,
    -2.389_262_740_788_105e-2,
    -2.217_336_361_473_099e-2,
    -1.718_617_867_653_9e-2,
    -7.803_486_357_818_212e-3,
    7.233_220_941_485_174e-3,
    2.923_705_518_125_923_5e-2,
    5.945_435_836_702_709_5e-2,
    9.888_798_411_117_194e-2,
    1.480_555_524_115_715_3e-1,
    2.066_750_195_280_718_5e-1,
    2.732_738_571_700_622_5e-1,
    3.447_246_154_841_129e-1,
];

/// Counts total hypotheses `>= lambda` across observed sorted `slots` plus the
/// `n - slots.len()` implicit trailing ones.
#[inline]
fn count_at_least<T: Float>(sorted: &[&mut T], n: usize, lambda: f64) -> usize {
    let idx = sorted.partition_point(|s| (**s).into() < lambda);
    n - idx
}

/// Evaluates `pi0(lambda)` on the default 19-point grid.
fn grid_counts_and_pi0<T: Float>(sorted: &[&mut T], n: usize) -> ([usize; 19], [f64; 19]) {
    let nf = n as f64;
    let mut counts = [0_usize; 19];
    let mut pi0_grid = [0.0_f64; 19];
    for (j, &lambda) in LAMBDA_GRID.iter().enumerate() {
        let w = count_at_least(sorted, n, lambda);
        counts[j] = w;
        pi0_grid[j] = (w as f64) / (nf * (1.0 - lambda));
    }
    (counts, pi0_grid)
}

/// Computes `quantile(pi0_grid, probs = 0.1)` matching R's `stats:::quantile.default`
/// (`type = 7`) operation order (`(1 - h) * lo + h * hi` with `h = (1 + 18 * 0.1) - 2`).
fn quantile_10_of_19(mut values: [f64; 19]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let lo = values[1];
    let hi = values[2];
    if hi.to_bits() == lo.to_bits() {
        lo
    } else {
        let index = 1.0 + 18.0 * 0.1;
        let h = index - 2.0;
        (1.0 - h) * lo + h * hi
    }
}

/// Returns `None` for a BH fallback so a valid `pi0 = 1` keeps qvalue's rounding.
fn estimate_pi0<T: Float>(sorted: &[&mut T], n: usize, mode: Pi0) -> Option<f64> {
    let raw = match mode.0 {
        Pi0Kind::Fixed(pi0) => return Some(pi0),
        Pi0Kind::Lambda(lambda) => {
            let w = count_at_least(sorted, n, lambda);
            ((w as f64) / (n as f64)) / (1.0 - lambda)
        }
        Pi0Kind::Bootstrap => {
            let (counts, pi0_grid) = grid_counts_and_pi0(sorted, n);
            if counts[LAMBDA_GRID.len() - 1] == 0 {
                return None;
            }
            let min_pi0 = quantile_10_of_19(pi0_grid);
            let nf = n as f64;
            let nf_sq = nf * nf;

            let mut best_mse = f64::INFINITY;
            let mut best_pi0 = 1.0_f64;
            for j in 0..LAMBDA_GRID.len() {
                let w = counts[j] as f64;
                let one_minus_l = 1.0 - LAMBDA_GRID[j];
                // Match Bioconductor `qvalue::pi0est`:
                // `(W / (m^2 * (1 - lambda)^2)) * (1 - W / m) + (pi0 - minpi0)^2`.
                let var = (w / (nf_sq * (one_minus_l * one_minus_l))) * (1.0 - w / nf);
                let bias = pi0_grid[j] - min_pi0;
                let mse = var + bias * bias;
                if mse < best_mse {
                    best_mse = mse;
                    best_pi0 = pi0_grid[j];
                } else if mse.to_bits() == best_mse.to_bits() && pi0_grid[j] < best_pi0 {
                    best_pi0 = pi0_grid[j];
                }
            }
            best_pi0
        }
        Pi0Kind::Smoother => {
            let (counts, pi0_grid) = grid_counts_and_pi0(sorted, n);
            if counts[LAMBDA_GRID.len() - 1] == 0 {
                return None;
            }
            let mut acc = 0.0_f64;
            for (&w, &p) in SMOOTHER_WEIGHTS.iter().zip(&pi0_grid) {
                acc += w * p;
            }
            acc
        }
    };

    (raw > 0.0).then(|| raw.min(1.0))
}

pub(crate) fn qvalue<'a, T, I>(iter: I, explicit_n: Option<usize>, mode: Pi0) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, |slots, n| {
        qvalue_impl(slots, n, mode);
    })
}

fn qvalue_impl<T: Float>(slots: &mut [&mut T], n: usize, mode: Pi0) {
    if n <= 1 && !matches!(mode.0, Pi0Kind::Fixed(_)) {
        return;
    }
    let Some(pi0) = estimate_pi0(slots, n, mode) else {
        return benjamini_hochberg_impl(slots, n);
    };
    let nf = n as f64;

    let lp = slots.len();
    // Match Bioconductor `qvalue::qvalue`:
    // `pi0 * pmin(1, cummin(p * n / rank))` in descending order.
    let mut running_min = 1.0_f64;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        let rank = (lp - step) as f64;
        let p: f64 = (**slot).into();
        running_min = min_non_nan(running_min, (p * nf) / rank);
        **slot = T::from_f64(pi0 * running_min);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi0_lambda_rejects_out_of_range_values() {
        for bad in [-0.1, 1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = Pi0::lambda(bad).expect_err("invalid lambda");
            assert!(matches!(err, Error::InvalidLambda { .. }));
        }
    }

    #[test]
    fn pi0_fixed_rejects_out_of_range_values() {
        for bad in [0.0, -0.5, 1.0 + f64::EPSILON, f64::NAN, f64::INFINITY] {
            let err = Pi0::fixed(bad).expect_err("invalid pi0");
            assert!(matches!(err, Error::InvalidPi0 { .. }));
        }
    }

    #[test]
    fn pi0_lambda_normalizes_negative_zero_and_defaults_to_bootstrap() {
        assert_eq!(
            Pi0::lambda(-0.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid")
        );
        assert_eq!(Pi0::default(), Pi0::bootstrap());
    }

    #[test]
    fn qvalue_fixed_pi0_scales_bh_values() {
        // BH = [0.02, 0.04, 0.04, 0.04]; pi0 = 0.5 halves each value.
        let mut p = [0.005_f64, 0.03, 0.035, 0.04];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        for (g, w) in p.iter().zip([0.01, 0.02, 0.02, 0.02]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_fixed_pi0_caps_padded_values_at_pi0() {
        // n = 6: BH = [0.24, 1.0]; pi0 = 0.5 scales to [0.12, 0.5].
        let mut p = [0.04_f64, 0.5];
        qvalue(p.iter_mut(), Some(6), Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        assert!((p[0] - 0.12).abs() <= 1e-15);
        assert_eq!(p[1].to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn qvalue_fixed_pi0_scales_single_element() {
        let mut p = [0.2_f64];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.5).expect("valid")).expect("valid p-values");
        assert!((p[0] - 0.1).abs() <= 1e-15);
    }

    #[test]
    fn qvalue_fixed_pi0_matches_bioconductor_at_threshold() {
        // `0.8 * ((0.0625 * 3) / 3) == 0.05` (all 3 significant at <= 0.05).
        let mut p = [0.0625_f64; 3];
        qvalue(p.iter_mut(), None, Pi0::fixed(0.8).expect("valid")).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&x| x <= 0.05).count(), 3);
        assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3]);
    }

    #[test]
    fn qvalue_lambda_estimates_pi0_from_tail_fraction() {
        // 1 of 4 values >= 0.5 => pi0 = 1 / (4 * 0.5) = 0.5; BH = [0.04, 0.04, 0.08, 0.8].
        let mut p = [0.01_f64, 0.02, 0.06, 0.8];
        qvalue(p.iter_mut(), None, Pi0::lambda(0.5).expect("valid")).expect("valid p-values");
        for (g, w) in p.iter().zip([0.02, 0.02, 0.04, 0.4]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_lambda_zero_matches_fixed_one() {
        let mut by_lambda = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        qvalue(by_lambda.iter_mut(), None, Pi0::lambda(0.0).expect("valid"))
            .expect("valid p-values");

        let mut by_fixed = [0.04_f64, 0.001, 0.2, 0.01, 0.05];
        qvalue(by_fixed.iter_mut(), None, Pi0::fixed(1.0).expect("valid")).expect("valid p-values");

        assert_eq!(by_lambda.map(f64::to_bits), by_fixed.map(f64::to_bits));
        for (g, w) in by_lambda.iter().zip([0.0625, 0.005, 0.2, 0.025, 0.0625]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn qvalue_falls_back_to_bh_when_pi0_estimate_is_zero() {
        // All p = 0.05 lie below every data-driven lambda threshold, so pi0_hat = 0 -> BH ([0.05; 3]).
        for mode in [
            Pi0::lambda(0.5).expect("valid"),
            Pi0::bootstrap(),
            Pi0::smoother(),
        ] {
            let mut p = [0.05_f64; 3];
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3], "{mode:?}");
        }
    }

    #[test]
    fn qvalue_unit_pi0_keeps_bioconductor_rounding_order() {
        // With valid pi0 = 1.0, Bioconductor computes `(0.05 * 3.0) / 3.0 == 0.05000000000000001`.
        for mode in [
            Pi0::fixed(1.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid"),
        ] {
            let mut p = [0.05_f64; 3];
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(
                p.map(f64::to_bits),
                [0.050_000_000_000_000_01_f64.to_bits(); 3],
                "{mode:?}"
            );
        }
    }

    #[test]
    fn qvalue_grid_estimators_fall_back_to_bh_when_max_p_below_final_grid_point() {
        // Bioconductor's grid estimators fail when max(p) < 0.95; both fall back to BH.
        let mut p = [0.01_f64; 20];
        p[19] = 0.91;

        let mut bh = p;
        super::super::benjamini_hochberg(bh.iter_mut(), None).expect("valid p-values");

        for mode in [Pi0::smoother(), Pi0::bootstrap()] {
            let mut got = p;
            qvalue(got.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(got.map(f64::to_bits), bh.map(f64::to_bits), "{mode:?}");
        }
    }

    #[test]
    fn qvalue_grid_estimators_run_when_max_p_reaches_0_95_or_is_padded() {
        let mut base = [0.01_f64; 20];
        base[19] = 0.95;

        let mut bh = base;
        super::super::benjamini_hochberg(bh.iter_mut(), None).expect("valid p-values");

        for mode in [Pi0::smoother(), Pi0::bootstrap()] {
            let mut at_boundary = base;
            let mut padded = [0.01_f64; 19];

            qvalue(at_boundary.iter_mut(), None, mode).expect("valid p-values");
            qvalue(padded.iter_mut(), Some(20), mode).expect("valid p-values");

            assert!(at_boundary[0] < bh[0], "{mode:?}");
            for (g, w) in padded.iter().zip(&at_boundary[..19]) {
                assert_eq!(g.to_bits(), w.to_bits(), "{mode:?}");
            }
        }
    }

    #[test]
    fn qvalue_bootstrap_matches_bioconductor_on_grid_boundary() {
        // `seq(0.05, 0.95, 0.05)[3]` is `0.15000000000000002` (> 0.15).
        let mut p = [0.041_f64, 0.15, 1.0];
        qvalue(p.iter_mut(), None, Pi0::bootstrap()).expect("valid p-values");
        let want = [
            0.048_235_294_117_647_064,
            0.088_235_294_117_647_06,
            0.392_156_862_745_098_1,
        ];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g:.17e}, want {w:.17e}");
        }
    }

    #[test]
    fn qvalue_estimators_recover_null_proportion_on_signal_null_mixture() {
        // 40% signal near 0 + 60% uniform nulls in [0, 1] => true pi0 = 0.6.
        // At rank = n, q[99] == pi0 * p[99], so `q[99] / p[99]` recovers the estimated pi0.
        let mut mixture = [0.0_f64; 100];
        for (i, slot) in mixture[..40].iter_mut().enumerate() {
            *slot = 1e-4 * ((i + 1) as f64);
        }
        for (i, slot) in mixture[40..].iter_mut().enumerate() {
            *slot = ((i as f64) + 0.5) / 60.0;
        }

        for mode in [
            Pi0::bootstrap(),
            Pi0::smoother(),
            Pi0::lambda(0.5).expect("valid"),
        ] {
            let mut p = mixture;
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            let pi0 = p[99] / mixture[99];
            assert!((pi0 - 0.6).abs() < 0.05, "{mode:?}: pi0={pi0}");
        }
    }
}
