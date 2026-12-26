use crate::utils::{apply_unsorted_iter, apply_unsorted_slice};
use crate::{Error, Float};

use super::{clamp_one, fused_mul_usize, is_large_usize};

pub(crate) fn bonferroni<T: Float>(p: &mut [T], explicit_n: Option<usize>) -> Result<(), Error> {
    apply_unsorted_slice(p, explicit_n, |p, n, n_non_nan| {
        if is_large_usize(n) {
            bonferroni_slice_impl::<T, true>(p, n, n_non_nan);
        } else {
            bonferroni_slice_impl::<T, false>(p, n, n_non_nan);
        }
    })
}

fn bonferroni_slice_impl<T: Float, const LARGE: bool>(p: &mut [T], n: usize, n_non_nan: usize) {
    if n_non_nan == p.len() {
        for x in p.iter_mut() {
            bonferroni_scale_element::<T, LARGE>(x, n);
        }
    } else {
        for x in p.iter_mut() {
            if !x.is_nan() {
                bonferroni_scale_element::<T, LARGE>(x, n);
            }
        }
    }
}

pub(crate) fn bonferroni_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_unsorted_iter(iter, explicit_n, |slots, n| {
        if is_large_usize(n) {
            bonferroni_iter_impl::<T, true>(slots, n);
        } else {
            bonferroni_iter_impl::<T, false>(slots, n);
        }
    })
}

fn bonferroni_iter_impl<T: Float, const LARGE: bool>(slots: &mut [&mut T], n: usize) {
    for slot in slots {
        bonferroni_scale_element::<T, LARGE>(*slot, n);
    }
}

#[inline]
fn bonferroni_scale_element<T: Float, const LARGE: bool>(p: &mut T, n: usize) {
    let value: f64 = (*p).into();
    *p = T::from_f64(clamp_one(fused_mul_usize::<LARGE>(value, n)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonferroni_scales_by_n_and_clamps_to_one() {
        let input = [0.0_f64, 0.01, 0.25, 0.5, 1.0];
        let want = [0.0, 0.05, 1.0, 1.0, 1.0];

        let mut via_iter = input;
        bonferroni_iter(via_iter.iter_mut(), None).expect("valid p-values");
        for (g, w) in via_iter.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        let mut via_slice = input;
        bonferroni(&mut via_slice, None).expect("valid p-values");
        for (g, w) in via_slice.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }
    }

    #[test]
    fn bonferroni_supports_n_greater_than_len() {
        let mut via_iter = [0.02_f64, 0.15];
        bonferroni_iter(via_iter.iter_mut(), Some(10)).expect("valid p-values");
        assert!((via_iter[0] - 0.2).abs() <= 1e-15);
        assert_eq!(via_iter[1].to_bits(), 1.0_f64.to_bits());

        let mut via_slice = [0.02_f64, 0.15];
        bonferroni(&mut via_slice, Some(10)).expect("valid p-values");
        assert!((via_slice[0] - 0.2).abs() <= 1e-15);
        assert_eq!(via_slice[1].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn bonferroni_slice_preserves_nans() {
        let mut with_nan = [0.01_f64, f64::from_bits(0x7ff8_0000_0000_0042), 0.3];
        bonferroni(&mut with_nan, Some(4)).expect("valid p-values");
        assert!((with_nan[0] - 0.04).abs() <= 1e-15);
        assert_eq!(with_nan[1].to_bits(), 0x7ff8_0000_0000_0042);
        assert_eq!(with_nan[2].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn bonferroni_f32_uses_n_beyond_f32_integer_precision() {
        // n = 2^24 + 1 truncates to 2^24 in f32 (0.1875); f64 arithmetic keeps +1 (0.18750001).
        let n = (1 << 24) + 1;
        let mut p = [3.0_f32 * 2.0_f32.powi(-28)];
        bonferroni(&mut p, Some(n)).expect("valid f32");
        assert_eq!(p[0].to_bits(), 0.187_500_01_f32.to_bits());
    }
}
