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
    // Šidák (1967): `1 - (1 - x)^n` for each non-NaN element `x` in `p`.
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
    // Šidák (1967): `1 - (1 - **slot)^n` for each `slot` in `slots`.
    let nf = n as f64;
    for slot in slots.iter_mut() {
        **slot = T::from_f64(sidak_scale((**slot).into(), nf));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidak_matches_closed_form() {
        // n = 4: 1 - (1 - p)^4 for p in [0.0, 0.2, 0.5, 1.0].
        let input = [0.0_f64, 0.2, 0.5, 1.0];
        let want = [0.0, 0.5904, 0.9375, 1.0];

        let mut via_iter = input;
        sidak_iter(via_iter.iter_mut(), None).expect("valid p-values");
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        sidak(&mut via_slice, None).expect("valid p-values");
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn sidak_slice_preserves_nans() {
        // n = 2: 1 - 0.5^2 = 0.75, 1 - 0.8^2 = 0.36.
        let mut p = [0.5_f64, f64::NAN, 0.2];
        sidak(&mut p, None).expect("valid p-values");
        assert!((p[0] - 0.75).abs() <= 1e-15);
        assert!(p[1].is_nan());
        assert!((p[2] - 0.36).abs() <= 1e-15);
    }

    #[test]
    fn sidak_avoids_small_p_cancellation_f64() {
        // 1 - (1 - 1e-12)^10 = 1e-11 - 4.5e-23 + ...
        let mut p = [1e-12_f64];
        sidak(&mut p, Some(10)).expect("valid p-values");
        let want = 9.999_999_999_955e-12_f64;
        assert!(
            (p[0] - want).abs() <= 1e-26,
            "got {:.17e}, want {:.17e}",
            p[0],
            want
        );
    }

    #[test]
    fn sidak_avoids_small_p_underflow_f32() {
        // Naive `1.0_f32 - (1.0 - 1e-9)^10` underflows to 0.0 in f32.
        let mut p = [1e-9_f32];
        sidak(&mut p, Some(10)).expect("valid f32");
        assert!((p[0] - 1e-8_f32).abs() <= 1e-14_f32, "got {:.8e}", p[0]);
    }
}
