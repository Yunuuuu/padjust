// Exclude NEON kernels on soft-float AArch64 targets, which disallow
// `#[target_feature(enable = "neon")]` (rust-lang/rust#134375).
#[cfg(all(
    target_arch = "aarch64",
    not(target_abi = "softfloat"),
    any(test, target_feature = "neon")
))]
mod aarch64;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(test, target_feature = "fma")
))]
mod x86;

/// Evaluates `a * b + c` with a single IEEE 754 rounding using a compile-time
/// hardware FMA instruction when enabled by the target, or returns `None` so
/// callers can take their fast non-FMA path without software-FMA overhead.
///
/// - On `aarch64+neon` (hard-float) and `x86`/`x86_64` built with `+fma`,
///   compiles unconditionally to `Some(fmadd/vfmadd)`.
/// - On all other targets, compiles unconditionally to `None`.
#[inline]
#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Some on targets with compile-time FMA and None otherwise"
)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> Option<f64> {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        // SAFETY: compile-time `target_feature = "fma"` guarantees FMA support.
        Some(unsafe { x86::fma(a, b, c) })
    }
    #[cfg(all(
        target_arch = "aarch64",
        not(target_abi = "softfloat"),
        target_feature = "neon"
    ))]
    {
        // SAFETY: compile-time `target_feature = "neon"` guarantees AArch64 FMA support.
        Some(unsafe { aarch64::fma(a, b, c) })
    }
    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        all(
            target_arch = "aarch64",
            not(target_abi = "softfloat"),
            target_feature = "neon"
        ),
    )))]
    {
        let _ = (a, b, c);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::fma;

    #[test]
    fn fma_matches_std_mul_add_when_available() {
        let cases = [
            (0.0, 0.0, 0.0),
            (-0.0, 1.0, -0.0),
            (0.3, 10.0, -3.0),
            (0.040_817_161_985_489_49, 0.612_487_463_211_859_4, -0.025),
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (1.0 / 3.0, 3.0, -1.0),
            (core::f64::consts::PI, core::f64::consts::LN_2, -2.0),
            (1e-100, 1e100, -1.0),
            (1e308, 2.0, -1.5e308),
        ];

        for (a, b, c) in cases {
            if let Some(got) = fma(a, b, c) {
                let want = a.mul_add(b, c);
                assert_eq!(got.to_bits(), want.to_bits(), "a={a}, b={b}, c={c}");
            }
        }
    }
}
