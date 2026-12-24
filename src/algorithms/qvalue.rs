use core::hash::{Hash, Hasher};
use core::mem;

use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

/// Validated estimator for the proportion of true null hypotheses `pi0` used
/// by [`Method::QValue`](crate::Method::QValue).
///
/// Constructors validate their arguments up front so every `Pi0` value is
/// guaranteed valid. When a data-driven estimator yields `pi0 <= 0.0` (for
/// example when all observed p-values fall below the tuning threshold), it
/// falls back conservatively to `1.0` (standard Benjamini–Hochberg).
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
    #[inline]
    #[must_use]
    pub const fn bootstrap() -> Self {
        Self(Pi0Kind::Bootstrap)
    }

    /// Natural cubic smoothing spline (`df = 3`) over
    /// `lambda = 0.05, 0.10, ..., 0.95` evaluated at `0.95` (Storey &
    /// Tibshirani, 2003; matches Bioconductor `qvalue` `pi0.method = "smoother"`).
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

/// Default 19-point tuning grid `seq(0.05, 0.95, 0.05)` matching Bioconductor
/// `qvalue::pi0est`.
const LAMBDA_GRID: [f64; 19] = [
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95,
];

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

/// Computes `quantile(pi0_grid, probs = 0.1)` using R's default `type = 7`
/// linear interpolation over 19 elements (`h = 18 * 0.1 = 1.8`).
fn quantile_10_of_19(mut values: [f64; 19]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[1] + 0.8 * (values[2] - values[1])
}

/// Estimates `pi0` in `(0.0, 1.0]`, falling back conservatively to `1.0` (BH)
/// if the raw estimate is `<= 0.0`.
fn estimate_pi0<T: Float>(sorted: &[&mut T], n: usize, mode: Pi0) -> f64 {
    let raw = match mode.0 {
        Pi0Kind::Fixed(pi0) => return pi0,
        Pi0Kind::Lambda(lambda) => {
            let w = count_at_least(sorted, n, lambda);
            (w as f64) / ((n as f64) * (1.0 - lambda))
        }
        Pi0Kind::Bootstrap => {
            let (counts, pi0_grid) = grid_counts_and_pi0(sorted, n);
            let min_pi0 = quantile_10_of_19(pi0_grid);
            let nf = n as f64;

            let mut best_mse = f64::INFINITY;
            let mut best_pi0 = 1.0_f64;
            for j in 0..LAMBDA_GRID.len() {
                let w = counts[j] as f64;
                let denom = nf * (1.0 - LAMBDA_GRID[j]);
                let var = (w / (denom * denom)) * (1.0 - w / nf);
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
            let (_, pi0_grid) = grid_counts_and_pi0(sorted, n);
            let mut acc = 0.0_f64;
            for (&w, &p) in SMOOTHER_WEIGHTS.iter().zip(&pi0_grid) {
                acc += w * p;
            }
            acc
        }
    };

    if raw <= 0.0 { 1.0 } else { raw.min(1.0) }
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
    let pi0 = estimate_pi0(slots, n, mode);
    let pi0_t = T::from_f64(pi0);
    let qn = pi0_t * T::from_usize(n);

    let lp = slots.len();
    // Upper bound is `pi0` (the estimated FDR when all `n` hypotheses are
    // rejected), which also accounts for `n - lp` implicit trailing ones.
    let mut running_min = pi0_t;
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        // Storey (2002): q_(k) = min(pi0, min_{r >= k} (pi0 * n / r) * p_(r))
        let rank = T::from_usize(lp - step);
        running_min = min_non_nan(running_min, (qn / rank) * **slot);
        **slot = running_min;
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_qvalue(input: &[f64], n: usize, mode: Pi0) -> Vec<f64> {
        let mut buf = input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        slots.sort_unstable_by_key(|s| (**s).abs().to_bits());
        qvalue_impl(&mut slots, n, mode);
        buf
    }

    #[test]
    fn fixed_pi0_and_lambda_match_analytical_values() {
        // pi0 = 1.0 matches BH exactly.
        let p = [0.005, 0.03, 0.035, 0.04];
        let got_one = run_qvalue(&p, 4, Pi0::fixed(1.0).expect("valid"));
        let want_bh = [0.02, 0.04, 0.04, 0.04];
        for (g, w) in got_one.iter().zip(want_bh) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // pi0 = 0.5 scales BH by 0.5 and caps at pi0.
        let got_half = run_qvalue(&p, 4, Pi0::fixed(0.5).expect("valid"));
        for (g, w) in got_half.iter().zip([0.01, 0.02, 0.02, 0.02]) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp: implicit trailing ones cap q-values at pi0.
        let padded = run_qvalue(&[0.04, 0.5], 6, Pi0::fixed(0.5).expect("valid"));
        assert!((padded[0] - 0.12).abs() <= 1e-15);
        assert!((padded[1] - 0.5).abs() <= 1e-15);

        // Fixed lambda = 0.5: 1 of 4 values >= 0.5 => pi0 = 1 / (4 * 0.5) = 0.5.
        let lam_p = [0.01, 0.02, 0.04, 0.8];
        let got_lam = run_qvalue(&lam_p, 4, Pi0::lambda(0.5).expect("valid"));
        assert!((got_lam[0] - 0.02).abs() <= 1e-15);
        assert!((got_lam[1] - 0.02).abs() <= 1e-15);
        assert!((got_lam[2] - (0.5 * (4.0 / 3.0) * 0.04)).abs() <= 1e-15);
        assert!((got_lam[3] - 0.4).abs() <= 1e-15);

        // All p < lambda falls back conservatively to pi0 = 1.0 (BH).
        let tiny = [0.001, 0.002, 0.003];
        let got_fb = run_qvalue(&tiny, 3, Pi0::lambda(0.5).expect("valid"));
        let want_fb = run_qvalue(&tiny, 3, Pi0::fixed(1.0).expect("valid"));
        for (g, w) in got_fb.iter().zip(want_fb) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    #[test]
    fn bootstrap_and_smoother_estimate_reasonable_pi0_on_signal_null_mixture() {
        // Deterministic 40% signal (near 0) + 60% uniform nulls in [0, 1].
        let mut p = Vec::with_capacity(100);
        for i in 0..40_usize {
            p.push(1e-4 * ((i + 1) as f64));
        }
        for i in 0..60_usize {
            p.push(((i as f64) + 0.5) / 60.0);
        }

        let mut buf_b = p.clone();
        let mut slots_b: Vec<&mut f64> = buf_b.iter_mut().collect();
        slots_b.sort_unstable_by_key(|s| (**s).abs().to_bits());
        let pi0_boot = estimate_pi0(&slots_b, p.len(), Pi0::bootstrap());
        let pi0_smooth = estimate_pi0(&slots_b, p.len(), Pi0::smoother());
        let pi0_half = estimate_pi0(&slots_b, p.len(), Pi0::lambda(0.5).expect("valid"));

        assert!((pi0_boot - 0.6).abs() < 0.05, "pi0_boot={pi0_boot}");
        assert!((pi0_smooth - 0.6).abs() < 0.05, "pi0_smooth={pi0_smooth}");
        assert!((pi0_half - 0.6).abs() < 0.05, "pi0_half={pi0_half}");
    }
}
