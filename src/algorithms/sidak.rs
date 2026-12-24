use crate::{Error, Float};

use super::{apply_elementwise, apply_iter, sidak_scale};

pub(crate) fn sidak<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_elementwise(p, explicit_n, sidak_elementwise_impl)
}

pub(crate) fn sidak_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_iter(iter, explicit_n, sidak_impl)
}

fn sidak_elementwise_impl<T: Float>(p: &mut [T], n: usize, non_nan_len: usize) {
    // Šidák (1967): adj_i = 1 - (1 - p_i)^n
    let nf = n as f64;
    if non_nan_len == p.len() {
        for x in p.iter_mut() {
            *x = T::from_f64(sidak_scale((*x).into(), nf));
        }
    } else {
        for x in p.iter_mut() {
            if !x.is_nan() {
                *x = T::from_f64(sidak_scale((*x).into(), nf));
            }
        }
    }
}

fn sidak_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // Šidák (1967): adj_i = 1 - (1 - p_i)^n
    let nf = n as f64;
    for slot in slots.iter_mut() {
        **slot = T::from_f64(sidak_scale((**slot).into(), nf));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_iter(input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        sidak_impl(&mut slots, n);
        buf
    }

    #[test]
    fn computes_exact_sidak_and_avoids_small_p_cancellation() {
        let input = [0.0, 0.01, 0.25, 0.5, 1.0];
        let want = [
            0.0,
            1.0 - 0.99_f64.powi(4),
            1.0 - 0.75_f64.powi(4),
            1.0 - 0.5_f64.powi(4),
            1.0,
        ];

        let got = run_iter(&input, 4);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // Slice fast-path matches both without and with NaN.
        let mut no_nan = input;
        sidak_elementwise_impl(&mut no_nan, 4, 5);
        for (g, w) in no_nan.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut with_nan = [0.01, f64::NAN, 0.5];
        sidak_elementwise_impl(&mut with_nan, 4, 2);
        assert!((with_nan[0] - (1.0 - 0.99_f64.powi(4))).abs() <= 1e-15);
        assert!(with_nan[1].is_nan());
        assert!((with_nan[2] - (1.0 - 0.5_f64.powi(4))).abs() <= 1e-15);

        // Small p-value precision: 1 - (1 - 1e-12)^10 = 1e-11 - 45e-24 + ...
        // Naive `1 - (1 - p)^n` loses ~12 digits here; ln1p/expm1 preserves full precision.
        let mut tiny = [1e-12_f64];
        sidak_elementwise_impl(&mut tiny, 10, 1);
        let expected_tiny = 1e-11_f64 - 4.5e-23_f64;
        assert!(
            (tiny[0] - expected_tiny).abs() <= 1e-26,
            "got {:.17e}, want {:.17e}",
            tiny[0],
            expected_tiny
        );

        // f32 small p-value would underflow to 0 with naive `1 - (1 - p)^n`.
        let mut tiny32 = [1e-9_f32];
        sidak_elementwise_impl(&mut tiny32, 10, 1);
        assert!(
            (tiny32[0] - 1e-8_f32).abs() <= 1e-14_f32,
            "got {:.8e}",
            tiny32[0]
        );
    }
}
