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
    use super::*;

    #[test]
    fn holm_sidak_enforces_step_down_cummax() {
        // 1-(1-0.01)^3 = 0.029701; 1-(1-0.012)^2 = 0.023856 -> held at 0.029701; 0.04 unchanged
        let mut got = [0.01, 0.012, 0.04];
        holm_sidak(got.iter_mut(), None).expect("valid p-values");
        let first = 1.0 - 0.99_f64.powi(3);
        let want = [first, first, 0.04];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn holm_sidak_supports_n_greater_than_len() {
        let mut padded = [0.05, 0.2];
        holm_sidak(padded.iter_mut(), Some(5)).expect("valid p-values");
        let w0 = 1.0 - 0.95_f64.powi(5);
        let w1 = w0.max(1.0 - 0.8_f64.powi(4));
        assert!((padded[0] - w0).abs() <= 1e-15);
        assert!((padded[1] - w1).abs() <= 1e-15);
    }

    #[test]
    fn holm_sidak_assigns_identical_bits_to_ties() {
        let mut ties = [0.02, 0.02, 0.02];
        holm_sidak(ties.iter_mut(), None).expect("valid p-values");
        let wt = 1.0 - 0.98_f64.powi(3);
        for &g in &ties {
            assert!((g - wt).abs() <= 1e-15);
            assert_eq!(g.to_bits(), ties[0].to_bits());
        }
    }

    #[test]
    fn holm_sidak_preserves_input_at_unit_exponent() {
        let mut got = [0.001_f64, 0.25];
        holm_sidak(got.iter_mut(), None).expect("valid p-values");
        assert_eq!(got[1].to_bits(), 0.25_f64.to_bits());
    }

    #[test]
    fn holm_sidak_keeps_running_max_at_unit_exponent() {
        let mut got = [0.2_f64, 0.25];
        holm_sidak(got.iter_mut(), None).expect("valid p-values");
        assert_eq!(got[1].to_bits(), got[0].to_bits());
    }
}
