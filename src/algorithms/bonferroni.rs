use crate::{Error, Float};

use super::{apply_elementwise, apply_iter, clamp_one};

pub(crate) fn bonferroni<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_elementwise(p, explicit_n, bonferroni_elementwise_impl)
}

pub(crate) fn bonferroni_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_iter(iter, explicit_n, bonferroni_impl)
}

fn bonferroni_elementwise_impl<T: Float>(p: &mut [T], n: usize, non_nan_len: usize) {
    // adj_i = min(1, n * p_i)
    let nf = n as f64;
    if non_nan_len == p.len() {
        for x in p.iter_mut() {
            let value: f64 = (*x).into();
            *x = T::from_f64(clamp_one(nf * value));
        }
    } else {
        for x in p.iter_mut() {
            if !x.is_nan() {
                let value: f64 = (*x).into();
                *x = T::from_f64(clamp_one(nf * value));
            }
        }
    }
}

fn bonferroni_impl<T: Float>(slots: &mut [&mut T], n: usize) {
    // adj_i = min(1, n * p_i)
    let nf = n as f64;
    for slot in slots.iter_mut() {
        let p: f64 = (**slot).into();
        **slot = T::from_f64(clamp_one(nf * p));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run_iter(input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        bonferroni_impl(&mut slots, n);
        buf
    }

    #[test]
    fn scales_by_n_and_clamps_to_one() {
        let got = run_iter(&[0.0, 0.01, 0.25, 0.5, 1.0], 4);
        let want = [0.0, 0.04, 1.0, 1.0, 1.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp
        let padded = run_iter(&[0.02, 0.15], 10);
        assert!((padded[0] - 0.2).abs() <= 1e-15);
        assert!((padded[1] - 1.0).abs() <= 1e-15);

        // Slice fast-path matches both with and without NaN.
        let mut no_nan = [0.0, 0.01, 0.25, 0.5, 1.0];
        bonferroni_elementwise_impl(&mut no_nan, 4, 5);
        for (g, w) in no_nan.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut with_nan = [0.01, f64::NAN, 0.3];
        bonferroni_elementwise_impl(&mut with_nan, 4, 2);
        assert!((with_nan[0] - 0.04).abs() <= 1e-15);
        assert!(with_nan[1].is_nan());
        assert!((with_nan[2] - 1.0).abs() <= 1e-15);
    }
}
