use crate::{Error, Float};

use super::{resolve_n, validate_iter, validate_slice};

pub(crate) fn none<T: Float>(p: &[T], explicit_n: Option<usize>) -> Result<(), Error> {
    let non_nan_len = validate_slice(p)?;
    resolve_n(explicit_n, non_nan_len)?;
    Ok(())
}

pub(crate) fn none_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let non_nan_len = validate_iter(iter.map(|s| *s))?;
    resolve_n(explicit_n, non_nan_len)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_without_modifying_bits() {
        let mut p = [0.0_f64, -0.0, f64::NAN, 0.25, 1.0];
        let orig = p.map(f64::to_bits);

        none(&p, None).expect("valid slice");
        none(&p, Some(5)).expect("valid explicit n");
        none_iter(p.iter_mut(), None).expect("valid iter");
        assert_eq!(p.map(f64::to_bits), orig);

        assert_eq!(
            none(&[0.1, 1.5], None),
            Err(Error::InvalidPValue {
                index: 1,
                value: 1.5,
            })
        );
        assert_eq!(
            none(&p, Some(3)),
            Err(Error::InvalidCount { n: 3, min_n: 4 })
        );
    }
}
