use crate::Float;

use super::clamp_one;

pub(crate) fn bonferroni<T: Float>(slots: &mut [&mut T], n: usize) {
    // adj_i = min(1, n * p_i)
    let nf = T::from_usize(n);
    for slot in slots.iter_mut() {
        **slot = clamp_one(nf * **slot);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn run(input: &[f64], n: usize) -> Vec<f64> {
        let mut buf = input.to_vec();
        let mut slots: Vec<&mut f64> = buf.iter_mut().collect();
        bonferroni(&mut slots, n);
        buf
    }

    #[test]
    fn scales_by_n_and_clamps_to_one() {
        let got = run(&[0.0, 0.01, 0.25, 0.5, 1.0], 4);
        let want = [0.0, 0.04, 1.0, 1.0, 1.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-15, "got {g}, want {w}");
        }

        // n > lp
        let padded = run(&[0.02, 0.15], 10);
        assert!((padded[0] - 0.2).abs() <= 1e-15);
        assert!((padded[1] - 1.0).abs() <= 1e-15);
    }
}
