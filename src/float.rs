pub(crate) mod private {
    use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

    pub trait Sealed:
        Copy
        + PartialOrd
        + Into<f64>
        + Neg<Output = Self>
        + Add<Output = Self>
        + AddAssign
        + Sub<Output = Self>
        + Mul<Output = Self>
        + Div<Output = Self>
    {
        type Bits: Ord;

        const ZERO: Self;
        const ONE: Self;

        fn from_usize(n: usize) -> Self;
        fn from_f64(x: f64) -> Self;
        fn is_nan(self) -> bool;
        fn abs(self) -> Self;
        fn to_bits(self) -> Self::Bits;
        #[cfg(feature = "std")]
        fn ln_1p(self) -> Self;
        #[cfg(feature = "std")]
        fn exp_m1(self) -> Self;
    }

    impl Sealed for f32 {
        type Bits = u32;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

        #[inline]
        fn from_usize(n: usize) -> Self {
            n as Self
        }

        #[inline]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "downcast validated f64 scalar (such as pi0 in (0, 1]) to f32"
        )]
        fn from_f64(x: f64) -> Self {
            x as Self
        }

        #[inline]
        fn is_nan(self) -> bool {
            self.is_nan()
        }

        #[inline]
        fn abs(self) -> Self {
            self.abs()
        }

        #[inline]
        fn to_bits(self) -> u32 {
            self.to_bits()
        }

        #[cfg(feature = "std")]
        #[inline]
        fn ln_1p(self) -> Self {
            self.ln_1p()
        }

        #[cfg(feature = "std")]
        #[inline]
        fn exp_m1(self) -> Self {
            self.exp_m1()
        }
    }

    impl Sealed for f64 {
        type Bits = u64;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

        #[inline]
        fn from_usize(n: usize) -> Self {
            n as Self
        }

        #[inline]
        fn from_f64(x: f64) -> Self {
            x
        }

        #[inline]
        fn is_nan(self) -> bool {
            self.is_nan()
        }

        #[inline]
        fn abs(self) -> Self {
            self.abs()
        }

        #[inline]
        fn to_bits(self) -> u64 {
            self.to_bits()
        }

        #[cfg(feature = "std")]
        #[inline]
        fn ln_1p(self) -> Self {
            self.ln_1p()
        }

        #[cfg(feature = "std")]
        #[inline]
        fn exp_m1(self) -> Self {
            self.exp_m1()
        }
    }
}

/// Floating-point scalar type supported by `padjust` (`f32` and `f64`).
///
/// Computations run natively in `Self` precision. This trait is sealed and
/// cannot be implemented outside this crate.
pub trait Float: private::Sealed {}

impl Float for f32 {}
impl Float for f64 {}
