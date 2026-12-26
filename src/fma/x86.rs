#[cfg(target_arch = "x86")]
use core::arch::x86::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};

/// Evaluates `a * b + c` with a single rounding using `vfmadd*sd`.
///
/// # Safety
/// The CPU and operating system must support FMA (AVX + OSXSAVE + XCR0[1..=2] + FMA).
#[inline]
#[target_feature(enable = "fma")]
pub(super) unsafe fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[allow(
        unused_unsafe,
        reason = "target-feature intrinsics are unsafe in Rust 1.85 MSRV and safe in newer compilers"
    )]
    unsafe {
        _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn x86_fma_matches_std_mul_add_on_rounding_boundaries() {
        if !std::is_x86_feature_detected!("fma") {
            return;
        }
        for (a, b, c) in [
            (0.040_817_161_985_489_49, 0.612_487_463_211_859_4, -0.025),
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (0.3, 10.0, -3.0),
            (-0.0, 1.0, -0.0),
        ] {
            // SAFETY: checked with `is_x86_feature_detected!("fma")` above.
            let got = unsafe { super::fma(a, b, c) };
            let want = a.mul_add(b, c);
            assert_eq!(got.to_bits(), want.to_bits(), "a={a}, b={b}, c={c}");
        }
    }
}
