use core::hash::{Hash, Hasher};
use core::mem;

use crate::two_float::TwoFloat;
use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::benjamini_hochberg::{benjamini_hochberg_ratio, benjamini_hochberg_scale};
use super::fused_scale;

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
    if slots.last().is_none_or(|s| **s == T::ZERO)
        || (n <= 1 && !matches!(mode.0, Pi0Kind::Fixed(_)))
    {
        return;
    }
    match estimate_scale(slots, n, mode) {
        None => benjamini_hochberg_scale(slots, n.into(), 1.0),
        Some(QValueScale::Direct { scale, cap }) => {
            benjamini_hochberg_scale(slots, scale, cap);
        }
        Some(QValueScale::Ratio {
            numerator,
            denom,
            cap,
        }) => {
            benjamini_hochberg_ratio::<T, false>(slots, numerator, denom, cap);
        }
    }
}

enum QValueScale {
    Direct {
        scale: TwoFloat,
        cap: f64,
    },
    Ratio {
        numerator: TwoFloat,
        denom: TwoFloat,
        cap: f64,
    },
}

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
    /// Choose the estimate with the lowest mean squared error (MSE) over
    /// `lambda = 0.05, 0.10, ..., 0.95`. The bootstrap formula computes this
    /// error without resampling (Storey, Taylor, & Siegmund, 2004).
    /// See [`qvalue::pi0est`](https://bioconductor.org/packages/release/bioc/manuals/qvalue/man/qvalue.pdf#page=8)
    /// with `pi0.method = "bootstrap"`.
    ///
    /// If no p-value reaches `0.95`, the adjustment falls back to [`Method::BH`](crate::Method::BH).
    /// Implicit p-values of `1.0` count toward this threshold.
    #[inline]
    #[must_use]
    pub const fn bootstrap() -> Self {
        Self(Pi0Kind::Bootstrap)
    }

    /// Natural cubic smoothing spline with three degrees of freedom (`df = 3`) over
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
    /// (Storey, 2002). Divide the fraction of p-values at or above `lambda`
    /// by `1 - lambda` and cap the result at 1.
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

/// Precomputed reciprocals `1 / (1 - LAMBDA_GRID[i])` in `TwoFloat` precision.
const INV_ONE_MINUS_LAMBDA: [TwoFloat; 19] = {
    let mut inv = [TwoFloat::ZERO; 19];
    let mut i = 0;
    while i < 19 {
        inv[i] = TwoFloat::ONE.div(TwoFloat::new_sub(1.0, LAMBDA_GRID[i]));
        i += 1;
    }
    inv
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

/// Counts total hypotheses `>= lambda` across observed `sorted` values plus
/// the `n - sorted.len()` implicit trailing ones.
#[inline]
fn count_at_least<T: Float>(sorted: &[&mut T], n: usize, lambda: f64) -> usize {
    let idx = sorted.partition_point(|s| (**s).into() < lambda);
    n - idx
}

/// Evaluates `w / (1 - lambda)` as a `TwoFloat` for `0.0 <= lambda < 1.0`.
#[inline]
fn scale_at_lambda(w: usize, lambda: f64) -> TwoFloat {
    w / TwoFloat::new_sub(1.0, lambda)
}

/// Returns the uncapped `Ratio` scale `(w, 1 - lambda)` when `w < n * (1 - lambda)`,
/// avoiding an intermediate division before per-rank scaling.
#[inline]
fn ratio_at_lambda(w: usize, n: usize, lambda: f64) -> Option<QValueScale> {
    if w == 0 {
        return None;
    }
    let one_minus_l = TwoFloat::new_sub(1.0, lambda);
    let denom_n = one_minus_l * n;
    let w_tf = TwoFloat::from(w);
    if w_tf >= denom_n {
        return Some(QValueScale::Direct {
            scale: n.into(),
            cap: 1.0,
        });
    }
    Some(QValueScale::Ratio {
        numerator: w_tf,
        denom: one_minus_l,
        cap: fused_scale(1.0, w_tf, denom_n),
    })
}

/// Counts total hypotheses `>= lambda` across the default 19-point grid.
fn grid_counts<T: Float>(sorted: &[&mut T], n: usize) -> [usize; 19] {
    LAMBDA_GRID.map(|lambda| count_at_least(sorted, n, lambda))
}

/// Computes `quantile(values, probs = 0.1)` (`type = 7`, exact `0.2 * lo + 0.8 * hi`)
/// in `TwoFloat` precision.
fn quantile_10_of_19(mut values: [TwoFloat; 19]) -> TwoFloat {
    values.sort_unstable_by(|a, b| {
        a.hi()
            .total_cmp(&b.hi())
            .then_with(|| a.lo().total_cmp(&b.lo()))
    });
    let lo = values[1];
    let hi = values[2];
    if hi == lo { lo } else { (lo + 4.0 * hi) / 5.0 }
}

/// Estimates the BH scaling factor and cap, returning `None` when the estimator
/// degenerates and should fall back to BH.
fn estimate_scale<T: Float>(sorted: &[&mut T], n: usize, mode: Pi0) -> Option<QValueScale> {
    match mode.0 {
        Pi0Kind::Fixed(pi0) => Some(QValueScale::Direct {
            scale: TwoFloat::from(pi0) * n,
            cap: pi0,
        }),
        Pi0Kind::Lambda(lambda) => ratio_at_lambda(count_at_least(sorted, n, lambda), n, lambda),
        Pi0Kind::Bootstrap => {
            let counts = grid_counts(sorted, n);
            if counts[LAMBDA_GRID.len() - 1] == 0 {
                return None;
            }
            let inv_n = TwoFloat::ONE / n;
            let mut pi0_grid = [TwoFloat::ZERO; 19];
            for j in 0..LAMBDA_GRID.len() {
                pi0_grid[j] = inv_n * counts[j] * INV_ONE_MINUS_LAMBDA[j];
            }
            let min_pi0 = quantile_10_of_19(pi0_grid);
            let inv_n_cube = inv_n * inv_n * inv_n;

            let mut best_mse = TwoFloat::from(f64::INFINITY);
            let mut best_j = 0_usize;
            for j in 0..LAMBDA_GRID.len() {
                let w = counts[j];
                let inv_oml = INV_ONE_MINUS_LAMBDA[j];
                // Analytical binomial variance without `1 - w / n` cancellation.
                let var = TwoFloat::from(w) * (n - w) * (inv_n_cube * (inv_oml * inv_oml));
                let bias = pi0_grid[j] - min_pi0;
                let mse = var + bias * bias;
                if mse < best_mse || (mse == best_mse && pi0_grid[j] < pi0_grid[best_j]) {
                    best_mse = mse;
                    best_j = j;
                }
            }
            ratio_at_lambda(counts[best_j], n, LAMBDA_GRID[best_j])
        }
        Pi0Kind::Smoother => {
            let counts = grid_counts(sorted, n);
            if counts[LAMBDA_GRID.len() - 1] == 0 {
                return None;
            }
            let mut raw_scale = TwoFloat::ZERO;
            for j in 0..LAMBDA_GRID.len() {
                raw_scale += SMOOTHER_WEIGHTS[j] * scale_at_lambda(counts[j], LAMBDA_GRID[j]);
            }
            if raw_scale <= 0.0 {
                return None;
            }
            if raw_scale >= n {
                return Some(QValueScale::Direct {
                    scale: n.into(),
                    cap: 1.0,
                });
            }
            Some(QValueScale::Direct {
                scale: raw_scale,
                cap: (raw_scale / n).hi(),
            })
        }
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

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn qvalue_keeps_the_full_total_and_tail_counts() {
        let n = (1_usize << f64::MANTISSA_DIGITS) + 1;
        // For input 2 * p and pi0 = 0.5, the adjusted value is p * n, just above 0.05.
        let p = 0.05_f64 * f64::EPSILON / 2.0;
        let mut fixed = [2.0 * p];
        qvalue(fixed.iter_mut(), Some(n), Pi0::fixed(0.5).expect("valid")).expect("valid p-value");
        assert_eq!(fixed[0].to_bits(), 0.05_f64.to_bits() + 1);

        // Only the n implicit ones reach lambda, so the scale is n / (1 - lambda).
        let mut tail = [p];
        let mode = Pi0::lambda(f64::EPSILON / 8.0).expect("valid");
        qvalue(tail.iter_mut(), Some(n + 1), mode).expect("valid p-value");
        assert_eq!(tail[0].to_bits(), 0.05_f64.to_bits() + 1);

        // Even when `pi0 * n < 2^53`, `n > 2^53` must still refine midpoint rounding.
        let mut shrunk = [1.110_223_024_625_156_6e-17_f64];
        qvalue(
            shrunk.iter_mut(),
            Some((1_usize << 56) + 5),
            Pi0::fixed(0.0625).expect("valid"),
        )
        .expect("valid p-value");
        assert_eq!(shrunk[0].to_bits(), 0.050_000_000_000_000_01_f64.to_bits());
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

        // Exact `p * 1 / ((1 - lambda) * 4)` lies ~1.25e-16 ULP above `0.05 + 0.5 ULP`;
        // keeping `1 - lambda` in the denominator avoids intermediate division drift.
        let mut critical = [0.0_f64, 0.0, 0.0, 0.133_333_333_333_333_33, 1.0];
        qvalue(
            critical.iter_mut(),
            None,
            Pi0::lambda(0.333_333_333_333_333_4).expect("valid"),
        )
        .expect("valid p-values");
        assert_eq!(
            critical[3].to_bits(),
            0.050_000_000_000_000_01_f64.to_bits()
        );

        // Fixed `pi0 = 0.8`, `n = 9`: exact `p * 0.8 * 9` lies ~2.78e-17 ULP above
        // `0.05 + 0.5 ULP`, requiring midpoint refinement even for small `n`.
        let mut fixed_crit = [1.0_f64; 9];
        fixed_crit[0] = 0.006_944_444_444_444_445;
        qvalue(fixed_crit.iter_mut(), None, Pi0::fixed(0.8).expect("valid"))
            .expect("valid p-values");
        assert_eq!(
            fixed_crit[0].to_bits(),
            0.050_000_000_000_000_01_f64.to_bits()
        );

        // Exact `0.04081716198548949 * 0.6124874632118594 * 2` requires exact
        // `TwoFloat::new_mul` (54-bit truncated low products drop the deciding bit).
        let mut mul_crit = [0.0_f64, 0.040_817_161_985_489_49, 1.0, 1.0];
        qvalue(
            mul_crit.iter_mut(),
            None,
            Pi0::fixed(0.612_487_463_211_859_4).expect("valid"),
        )
        .expect("valid p-values");
        assert_eq!(
            mul_crit[1].to_bits(),
            0.050_000_000_000_000_01_f64.to_bits()
        );
        // With `lambda = u = 2^-1074`, `w = 3` (`u, 1, 1 >= u`), so rank 2 is
        // `3u / (2 * (1 - u)) = 1.5u + 1.5u^2`, which must stay at `2u`.
        let u = f64::from_bits(1);
        let mut sub = [0.0, u, 1.0, 1.0];
        qvalue(sub.iter_mut(), None, Pi0::lambda(u).expect("valid")).expect("valid p-values");
        assert_eq!(sub[1].to_bits(), 2);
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
        // No value in `p` reaches the fixed threshold of 0.5 or the final
        // grid threshold of 0.95. All three modes therefore fall back to BH.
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
    fn qvalue_unit_pi0_preserves_exact_threshold() {
        // Rounding `1.0 * (3 * 0.05) / 3` only once keeps the result at 0.05.
        for mode in [
            Pi0::fixed(1.0).expect("valid"),
            Pi0::lambda(0.0).expect("valid"),
        ] {
            let mut p = [0.05_f64; 3];
            qvalue(p.iter_mut(), None, mode).expect("valid p-values");
            assert_eq!(p.map(f64::to_bits), [0.05_f64.to_bits(); 3], "{mode:?}");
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
    fn qvalue_bootstrap_resolves_near_tied_mse_in_two_float() {
        // MSE at lambda = 0.30 is ~1.36e-18 lower than at lambda = 0.20,
        // flipping the 0.05 rejection count from 0 (in f64) to 25 (exact).
        let mut p = [0.0_f64; 60];
        p[..25].fill(0.037);
        p[25..32].fill(0.16);
        p[32..37].fill(0.26);
        p[37..41].fill(0.36);
        p[41..56].fill(0.81);
        p[56..60].fill(0.96);

        qvalue(p.iter_mut(), None, Pi0::bootstrap()).expect("valid p-values");
        assert_eq!(p.iter().filter(|&&q| q <= 0.05).count(), 25);
        assert!((p[0] - 0.048_628_571_428_571_43).abs() <= 1e-15);
    }

    #[test]
    fn qvalue_estimators_recover_null_proportion_on_signal_null_mixture() {
        // 40% signal near 0 + 60% uniform nulls in [0, 1] => true pi0 = 0.6.
        // At the last rank, `p[99] / mixture[99]` recovers the estimated `pi0`.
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
