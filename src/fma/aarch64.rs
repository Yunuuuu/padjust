use core::arch::aarch64::{vdup_n_f64, vfma_f64, vget_lane_f64};

/// Evaluates `a * b + c` with a single rounding using `AArch64` `fmadd` (`vfma_f64`).
///
/// Note that ARM ACLE `vfma_f64(acc, lhs, rhs)` computes `acc + lhs * rhs`,
/// so the addend `c` is passed as the first argument.
///
/// # Safety
/// The CPU must support `AArch64` NEON/FP (mandatory in ARMv8-A baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[allow(
        unused_unsafe,
        reason = "target-feature intrinsics are unsafe in Rust 1.85 MSRV and safe in newer compilers"
    )]
    unsafe {
        vget_lane_f64::<0>(vfma_f64(vdup_n_f64(c), vdup_n_f64(a), vdup_n_f64(b)))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn aarch64_fma_matches_std_mul_add_on_rounding_boundaries() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        for (a, b, c) in [
            (0.040_817_161_985_489_49, 0.612_487_463_211_859_4, -0.025),
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (0.3, 10.0, -3.0),
            (-0.0, 1.0, -0.0),
        ] {
            // SAFETY: checked with `is_aarch64_feature_detected!("neon")` above.
            let got = unsafe { super::fma(a, b, c) };
            let want = a.mul_add(b, c);
            assert_eq!(got.to_bits(), want.to_bits(), "a={a}, b={b}, c={c}");
        }
    }
}
