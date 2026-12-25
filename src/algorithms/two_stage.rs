use crate::{Error, Float};

use super::{apply_sorted_iter, min_non_nan};

pub(crate) fn two_stage<'a, T, I, const BKY: bool>(
    iter: I,
    explicit_n: Option<usize>,
) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    apply_sorted_iter(iter, explicit_n, two_stage_impl::<T, BKY>)
}

fn two_stage_impl<T: Float, const BKY: bool>(slots: &mut [&mut T], n: usize) {
    let nf = n as f64;
    let rejection_level = |p: f64, count: f64, rank: f64| {
        let (weighted, weighted_error) = product_with_error(p, count);
        let denominator = if BKY { rank - weighted } else { rank };
        if weighted > denominator {
            return 1.0;
        }
        let q = weighted / denominator;
        if q < f64::MIN_POSITIVE {
            return q;
        }

        let denominator_error = if BKY {
            (rank - denominator) - weighted - weighted_error
        } else {
            0.0
        };
        let (product, product_error) = product_with_error(q, denominator);
        let remainder = (weighted - product) - product_error;
        q + (remainder + weighted_error - q * denominator_error) / denominator
    };

    let mut min_level = 1.0;
    let mut first_rank = slots.len();
    for i in (0..slots.len()).rev() {
        let p: f64 = (*slots[i]).into();
        let rank = (i + 1) as f64;
        let (p, rank) = if n > slots.len() && p * nf >= rank {
            (1.0, nf)
        } else {
            (p, rank)
        };
        let second_stage = |rejected: usize| rejection_level(p, (n - rejected) as f64, rank);

        first_rank = first_rank.min(i);
        let mut second = second_stage(first_rank);
        while first_rank > 0 && second < min_level {
            let first_p: f64 = (*slots[first_rank - 1]).into();
            let first = rejection_level(first_p, nf, first_rank as f64);
            if first <= second {
                break;
            }
            min_level = min_non_nan(min_level, first);
            first_rank -= 1;
            second = second_stage(first_rank);
        }
        min_level = min_non_nan(min_level, second);
        *slots[i] = T::from_f64(min_level);
    }
}

#[inline]
fn product_with_error(x: f64, y: f64) -> (f64, f64) {
    const MASK: u64 = u64::MAX << f64::MANTISSA_DIGITS.div_ceil(2);
    let x_hi = f64::from_bits(x.to_bits() & MASK);
    let y_hi = f64::from_bits(y.to_bits() & MASK);
    let x_lo = x - x_hi;
    let y_lo = y - y_hi;
    let product = x * y;
    let error = ((x_hi * y_hi - product) + x_lo * y_hi + x_hi * y_lo) + x_lo * y_lo;
    (product, error)
}

#[cfg(test)]
mod tests {
    use super::two_stage;

    #[test]
    fn two_stage_returns_the_first_rejection_level_for_each_hypothesis() {
        let mut bh = [0.01_f64, 0.4];
        let mut bky = bh;
        two_stage::<_, _, false>(bh.iter_mut(), None).expect("valid");
        two_stage::<_, _, true>(bky.iter_mut(), None).expect("valid");

        for (got, want) in bh.into_iter().zip([0.02, 0.2]) {
            assert!((got - want).abs() <= 1e-15, "BH got {got}, want {want}");
        }
        for (got, want) in bky.into_iter().zip([1.0 / 49.0, 0.25]) {
            assert!((got - want).abs() <= 1e-15, "BKY got {got}, want {want}");
        }
    }

    #[test]
    fn two_stage_bh_handles_tied_bh_values_and_first_stage_jumps() {
        let mut p = [0.031_25_f64, 0.093_75, 0.140_625, 0.625];
        two_stage::<_, _, false>(p.iter_mut(), None).expect("valid");
        let expected = [0.125, 0.140_625, 0.140_625, 0.187_5];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_bky_rejects_all_four_at_exactly_one_half() {
        let mut p = [0.25_f64, 0.25, 0.25, 1.0];
        two_stage::<_, _, true>(p.iter_mut(), None).expect("valid");
        assert_eq!(p.map(f64::to_bits), [0.5_f64.to_bits(); 4]);
    }

    #[test]
    fn two_stage_treats_missing_comparisons_as_ones() {
        fn check<const BKY: bool>() {
            let mut p = [0.015_625_f64, 0.062_5, 1.0];
            let mut padded = [0.015_625_f64, 0.062_5, 1.0, 1.0];
            two_stage::<_, _, BKY>(p.iter_mut(), Some(4)).expect("valid");
            two_stage::<_, _, BKY>(padded.iter_mut(), None).expect("valid");
            assert_eq!(p.map(f64::to_bits), padded.map(f64::to_bits)[..3]);
        }

        check::<false>();
        check::<true>();
    }

    #[test]
    fn two_stage_bky_caps_values_at_one() {
        let mut p = [0.0_f64, 0.125, 1.0, 1.0, 1.0];
        two_stage::<_, _, true>(p.iter_mut(), None).expect("valid");
        let expected = [0.0, 1.0 / 3.0, 1.0, 1.0, 1.0];
        assert_eq!(p.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn two_stage_preserves_f64_precision_for_tied_values() {
        let mut bh = [0.003_f64; 3];
        let mut bky = [0.04_f64; 3];
        two_stage::<_, _, false>(bh.iter_mut(), Some(6)).expect("valid");
        two_stage::<_, _, true>(bky.iter_mut(), Some(7)).expect("valid");

        assert_eq!(bh.map(f64::to_bits), [0.006_f64.to_bits(); 3]);
        assert_eq!(
            bky.map(f64::to_bits),
            [0.102_941_176_470_588_24_f64.to_bits(); 3]
        );
    }

    #[test]
    fn two_stage_f32_rounds_only_after_final_scaling() {
        let mut bh = [0.001_f32, 0.012];
        let mut bky = bh;
        two_stage::<_, _, false>(bh.iter_mut(), Some(6)).expect("valid");
        two_stage::<_, _, true>(bky.iter_mut(), Some(6)).expect("valid");

        assert_eq!(bh[1].to_bits(), 0.030_000_001_f32.to_bits());
        assert_eq!(bky[1].to_bits(), 0.030_927_835_f32.to_bits());
    }
}
