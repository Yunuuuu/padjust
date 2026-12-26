use crate::utils::apply_sorted_iter;
use crate::{Error, Float};

use super::{fused_mul_usize, is_large_usize};

pub(crate) fn hochberg<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    #[cold]
    fn hochberg_large_impl_cold<T: Float>(slots: &mut [&mut T], n: usize) {
        hochberg_impl::<T, true>(slots, n);
    }

    apply_sorted_iter(iter, explicit_n, |slots, n| {
        if is_large_usize(n) {
            hochberg_large_impl_cold(slots, n);
        } else {
            hochberg_impl::<T, false>(slots, n);
        }
    })
}

pub(super) fn hochberg_impl<T: Float, const LARGE: bool>(slots: &mut [&mut T], n: usize) {
    if slots.last().is_none_or(|s| **s == T::ZERO) {
        return;
    }
    let lp = slots.len();
    let base = n - lp + 1;
    let mut running_min = 1.0_f64;
    // Hochberg (1988): step-up reverse cumulative min of `factor * p` (capped at `1.0`),
    // where `factor = (n - lp + 1) + step` grows toward `n` as rank decreases.
    for (step, slot) in slots.iter_mut().rev().enumerate() {
        if running_min > 0.0_f64 {
            let p: f64 = (**slot).into();
            let scaled = fused_mul_usize::<LARGE>(p, base + step);
            if scaled < running_min {
                running_min = scaled;
            }
        }
        **slot = T::from_f64(running_min);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hochberg_enforces_step_up_cummin() {
        // Reverse pass: 1 * 0.05 = 0.05; 2 * 0.04 = 0.08 -> pulled to 0.05; 3 * 0.01 = 0.03
        let mut got = [0.01_f64, 0.04, 0.05];
        hochberg(got.iter_mut(), None).expect("valid p-values");
        let want = [0.03, 0.05, 0.05];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn hochberg_supports_n_greater_than_len() {
        // Multipliers are 4 for largest, 5 for smallest.
        let mut padded = [0.05_f64, 0.3];
        hochberg(padded.iter_mut(), Some(5)).expect("valid p-values");
        assert!((padded[0] - 0.25).abs() <= 1e-15);
        assert_eq!(padded[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn hochberg_f32_uses_n_beyond_f32_integer_precision() {
        // n = 2^24 + 1 truncates to 2^24 in f32 (0.1875); f64 arithmetic keeps +1 (0.18750001).
        let n = (1 << 24) + 1;
        let mut p = [3.0_f32 * 2.0_f32.powi(-28)];
        hochberg(p.iter_mut(), Some(n)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.187_500_01_f32.to_bits());
    }
}
