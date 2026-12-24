use crate::{Error, Float};

use super::{apply_sorted_iter, max_non_nan, sidak_scale};

pub(crate) fn holm_sidak<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, holm_sidak_impl)
}

fn holm_sidak_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    if n <= 1 {
        return;
    }
    // Holm–Šidák: adj_(k) = min(1, max_{r <= k} (1 - (1 - p_(r))^(n - r + 1)))
    let mut running_max = 0.0_f64;
    for (step, slot) in slots.iter_mut().enumerate() {
        let exp = n - step;
        let p: f64 = (**slot).into();
        let scaled = if exp == 1 {
            p
        } else {
            sidak_scale(p, exp as f64)
        };
        running_max = max_non_nan(running_max, scaled);
        **slot = T::from_f64(running_max);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_sorted(sorted_input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = sorted_input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        holm_sidak_impl(&mut slots, n);
        buf
    }

    #[test]
    fn enforces_monotone_step_down_and_supports_larger_n() {
        // 1-(1-0.01)^3 = 0.029701; 1-(1-0.012)^2 = 0.023856 -> held up to 0.029701;
        // 1-(1-0.04)^1 = 0.04
        let got = run_sorted(&[0.01, 0.012, 0.04], 3);
        let first = 1.0 - 0.99_f64.powi(3);
        let want = [first, first, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp: exponents are 5 and 4.
        let padded = run_sorted(&[0.05, 0.2], 5);
        let w0 = 1.0 - 0.95_f64.powi(5);
        let w1 = w0.max(1.0 - 0.8_f64.powi(4));
        assert!((padded[0] - w0).abs() <= 1e-15);
        assert!((padded[1] - w1).abs() <= 1e-15);

        // Ties receive identical adjusted values.
        let ties = run_sorted(&[0.02, 0.02, 0.02], 3);
        let wt = 1.0 - 0.98_f64.powi(3);
        for &g in &ties {
            assert!((g - wt).abs() <= 1e-15);
            assert_eq!(g.to_bits(), ties[0].to_bits());
        }
    }
}
