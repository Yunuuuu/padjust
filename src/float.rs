mod private {
    pub trait Sealed: Copy + PartialOrd + Into<f64> {
        type Bits: Ord;

        const ZERO: Self;
        const ONE: Self;

        fn from_f64(x: f64) -> Self;
        fn is_nan(self) -> bool;
        fn abs(self) -> Self;
        fn to_bits(self) -> Self::Bits;
    }

    impl Sealed for f32 {
        type Bits = u32;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

        #[inline]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "round the final adjusted p-value to f32 for storage"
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
    }

    impl Sealed for f64 {
        type Bits = u64;

        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;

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
    }
}

/// Floating-point scalar type supported by `padjust` (`f32` and `f64`).
///
/// Adjustments use `f64` arithmetic and store the result in `Self`.
/// This trait is sealed and cannot be implemented outside this crate.
pub trait Float: private::Sealed {}

impl Float for f32 {}
impl Float for f64 {}
