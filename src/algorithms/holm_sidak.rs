use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::max_non_nan;
use super::sidak::sidak_scale;

pub(crate) fn holm_sidak<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, holm_sidak_impl)
}

fn holm_sidak_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    if n <= 1 || slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }
    // Holm–Šidák: step-down cumulative max of `1 - (1 - p)^exp` (`exp = n - step`).
    let mut running_max = 0.0_f64;
    for (step, slot) in slots.iter_mut().enumerate() {
        if running_max < 1.0 {
            let p: f64 = (**slot).into();
            let exp = n - step;
            running_max = max_non_nan(running_max, sidak_scale(p, exp));
        }
        **slot = T::from_f64(running_max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_sidak_enforces_step_down_cummax() {
        // 1 - 0.9^3 = 0.271; 1 - 0.9^2 = 0.19 -> held at 0.271; 1 - 0.5^1 = 0.5.
        let mut p = [0.1_f64, 0.1, 0.5];
        holm_sidak(p.iter_mut(), None).expect("valid p-values");
        let want = [0.271, 0.271, 0.5];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn holm_sidak_supports_n_greater_than_len() {
        // Exponents are 3 and 2: 1 - 0.8^3 = 0.488, 1 - 0.5^2 = 0.75.
        let mut p = [0.2_f64, 0.5];
        holm_sidak(p.iter_mut(), Some(3)).expect("valid p-values");
        assert!((p[0] - 0.488).abs() <= 1e-15);
        assert!((p[1] - 0.75).abs() <= 1e-15);
    }

    #[test]
    fn holm_sidak_assigns_identical_bits_to_ties() {
        let mut p = [0.1_f64, 0.1, 0.1];
        holm_sidak(p.iter_mut(), None).expect("valid p-values");
        assert!((p[0] - 0.271).abs() <= 1e-15);
        assert_eq!(p[0].to_bits(), p[1].to_bits());
        assert_eq!(p[1].to_bits(), p[2].to_bits());
    }

    #[test]
    fn holm_sidak_preserves_input_at_unit_exponent() {
        // Last rank has exponent 1, so 0.25 must not drift via expm1(ln1p(-0.25)).
        let mut p = [0.001_f64, 0.25];
        holm_sidak(p.iter_mut(), None).expect("valid p-values");
        assert_eq!(p[1].to_bits(), 0.25_f64.to_bits());
    }

    #[test]
    fn holm_sidak_keeps_running_max_at_unit_exponent() {
        // 1 - 0.8^2 = 0.36 > 0.25, so the running max carries into the unit-exponent rank.
        let mut p = [0.2_f64, 0.25];
        holm_sidak(p.iter_mut(), None).expect("valid p-values");
        assert!((p[0] - 0.36).abs() <= 1e-15);
        assert_eq!(p[1].to_bits(), p[0].to_bits());
    }
}
