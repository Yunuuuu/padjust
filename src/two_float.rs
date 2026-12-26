use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::fma::fma;

/// Double-double floating-point number represented as `hi + lo`, where `lo`
/// carries a correction to `hi` for subsequent arithmetic.
///
/// See [Muller & Rideau (2022), Definition 2.1](https://doi.org/10.1145/3484514).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct TwoFloat {
    hi: f64,
    lo: f64,
}

impl TwoFloat {
    pub(crate) const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    pub(crate) const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    /// Creates a `TwoFloat` from normalized components where `hi` is the
    /// rounded `f64` value of `hi + lo`.
    #[inline]
    const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// Returns the high component without applying the correction in `lo`.
    #[inline]
    pub(crate) const fn hi(&self) -> f64 {
        self.hi
    }

    #[inline]
    pub(crate) const fn lo(&self) -> f64 {
        self.lo
    }

    /// Knuth's `TwoSum` returns the rounded sum `x + y` and the part lost to
    /// rounding.
    ///
    /// See [Ogita, Rump & Oishi (2005), Algorithm 3.1](https://doi.org/10.1137/030601818).
    #[inline]
    pub(crate) const fn new_add(x: f64, y: f64) -> Self {
        let sum = x + y;
        let y_virtual = sum - x;
        let error = (x - (sum - y_virtual)) + (y - y_virtual);
        Self { hi: sum, lo: error }
    }

    #[inline]
    pub(crate) const fn new_sub(x: f64, y: f64) -> Self {
        Self::new_add(x, -y)
    }

    /// Exact product `x * y` as `hi + lo` via Veltkamp splitting and Dekker's
    /// multiplication (`TwoProduct`), usable in `const` contexts without
    /// hardware FMA.
    ///
    /// Exact for finite inputs where `|x|`, `|y| <= f64::MAX / (2^27 + 1)` and
    /// `|x * y|` does not underflow.
    ///
    /// See [Ogita, Rump & Oishi (2005), Algorithms 3.2 and 3.3](https://doi.org/10.1137/030601818).
    #[inline]
    pub(crate) const fn new_mul(x: f64, y: f64) -> Self {
        const SPLIT: f64 = ((1_u64 << f64::MANTISSA_DIGITS.div_ceil(2)) + 1) as f64;
        let cx = SPLIT * x;
        let x_hi = cx - (cx - x);
        let x_lo = x - x_hi;
        let cy = SPLIT * y;
        let y_hi = cy - (cy - y);
        let y_lo = y - y_hi;
        let product = x * y;
        let error = ((x_hi * y_hi - product) + x_lo * y_hi + x_hi * y_lo) + x_lo * y_lo;
        Self {
            hi: product,
            lo: error,
        }
    }

    /// Returns the exact product `x * y` as `hi + lo`, using compile-time
    /// hardware FMA when enabled by the target and falling back to
    /// [`Self::new_mul`] (Veltkamp/Dekker) otherwise.
    #[inline]
    pub(crate) fn new_mul_with_fma(x: f64, y: f64) -> Self {
        let product = x * y;
        if let Some(error) = fma(x, y, -product) {
            Self {
                hi: product,
                lo: error,
            }
        } else {
            Self::new_mul(x, y)
        }
    }

    #[inline]
    pub(crate) const fn new_div(x: f64, y: f64) -> Self {
        let q = x / y;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self { hi: q, lo: 0.0 };
        }
        let product = Self::new_mul(q, y);
        let remainder = (x - product.hi) - product.lo;
        Self::new_add(q, remainder / y)
    }

    /// Returns `x / y` as `hi + lo`, using compile-time hardware FMA for the
    /// exact residual `x - q * y` when enabled by the target and falling back
    /// to [`Self::new_div`] otherwise.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn new_div_with_fma(x: f64, y: f64) -> Self {
        let q = x / y;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self { hi: q, lo: 0.0 };
        }
        let remainder = fma(-q, y, x).unwrap_or_else(|| {
            let product = Self::new_mul(q, y);
            (x - product.hi) - product.lo
        });
        Self::new_add(q, remainder / y)
    }

    #[inline]
    pub(crate) const fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// Adds two `TwoFloat` values (`SloppyDWPlusDW`).
    ///
    /// With unit roundoff `u = 2^-53`, the relative error is at most `~3u^2`
    /// (~104 bits) when `self` and `rhs` have the same sign. Under severe
    /// opposite-sign cancellation (`self.hi + rhs.hi` near zero),
    /// `sum.lo + self.lo + rhs.lo` rounds in plain `f64`, so the `O(u^2)`
    /// relative error bound no longer holds and precision can drop toward
    /// plain `f64` (53 bits).
    ///
    /// See [Joldes, Muller & Popescu (2017), Algorithm 5](https://doi.org/10.1145/3121432).
    #[inline]
    pub(crate) const fn add(self, rhs: Self) -> Self {
        let sum = Self::new_add(self.hi, rhs.hi);
        Self::new_add(sum.hi, sum.lo + self.lo + rhs.lo)
    }

    #[inline]
    pub(crate) const fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    pub(crate) const fn mul(self, rhs: Self) -> Self {
        let product = Self::new_mul(self.hi, rhs.hi);
        Self::new_add(product.hi, product.lo + self.hi * rhs.lo + self.lo * rhs.hi)
    }

    #[inline]
    pub(crate) const fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::new(q, 0.0);
        }
        let product = Self::new_mul(q, rhs.hi);
        let remainder = (self.hi - product.hi) - product.lo + self.lo - q * rhs.lo;
        Self::new_add(q, remainder / rhs.hi)
    }

    /// Raises `self` to an integer power `n` by binary exponentiation,
    /// matching IEEE 754 special-value semantics.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::ONE;
        }
        let neg_result = self.hi.is_sign_negative() && (n & 1) != 0;
        let signed_zero = Self::new(if neg_result { -0.0 } else { 0.0 }, 0.0);
        let signed_inf = Self::new(
            if neg_result {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            0.0,
        );

        if self.hi.is_nan() {
            return Self::new(f64::NAN, 0.0);
        }
        if self.hi == 0.0 {
            return if n > 0 { signed_zero } else { signed_inf };
        }
        if !self.hi.is_finite() {
            return if n > 0 { signed_inf } else { signed_zero };
        }
        if n == 1 {
            return self;
        }

        let base = if n < 0 { Self::ONE.div(self) } else { self };
        if !base.hi.is_finite() {
            return signed_inf;
        }

        let exp = n.unsigned_abs();
        let mut bit = 1_u32 << (u32::BITS - 1 - exp.leading_zeros());
        let mut acc = base;
        bit >>= 1;
        while bit > 0 {
            acc = acc.mul(acc);
            if !acc.hi.is_finite() {
                return signed_inf;
            }
            if (exp & bit) != 0 {
                acc = acc.mul(base);
                if !acc.hi.is_finite() {
                    return signed_inf;
                }
            }
            bit >>= 1;
        }
        if acc.hi == 0.0 {
            return signed_zero;
        }
        acc
    }

    /// Returns `ln(self)` to double-double precision (~104+ bits) for
    /// `self > 0`, following IEEE 754 special values for non-positive and
    /// non-finite inputs.
    pub(crate) const fn ln(self) -> Self {
        const LN2: TwoFloat = TwoFloat::new(core::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
        const FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        // Shifting by FRACTION_BITS normalizes the smallest subnormal.
        // Keep two spare bits and subtract the same shift from the exponent below.
        const SUBNORMAL_SHIFT: u32 = FRACTION_BITS + 2;
        const SUBNORMAL_LIFT: f64 = 2_u64.pow(SUBNORMAL_SHIFT) as f64;

        const fn pow2(e: i32) -> f64 {
            f64::from_bits(((1023 + e).unsigned_abs() as u64) << FRACTION_BITS)
        }

        if self.hi.is_nan() || self.hi < 0.0 {
            return Self::new(f64::NAN, 0.0);
        }
        if self.hi == 0.0 {
            return Self::new(f64::NEG_INFINITY, 0.0);
        }
        if !self.hi.is_finite() {
            return Self::new(f64::INFINITY, 0.0);
        }

        let (normal_hi, normal_lo, exp_offset) = if self.hi < f64::MIN_POSITIVE {
            (
                self.hi * SUBNORMAL_LIFT,
                self.lo * SUBNORMAL_LIFT,
                SUBNORMAL_SHIFT,
            )
        } else {
            (self.hi, self.lo, 0)
        };
        let bits = normal_hi.to_bits();
        let mut shift = ((bits >> FRACTION_BITS) as i32) - 1023;
        let mut m_hi =
            f64::from_bits((bits & ((1_u64 << FRACTION_BITS) - 1)) | (1023_u64 << FRACTION_BITS));
        if m_hi >= core::f64::consts::SQRT_2 {
            m_hi *= 0.5;
            shift += 1;
        }
        // Split `2^-shift` into two normal powers of two so scaling `normal_lo`
        // never overflows or underflows for any `-1022 <= shift <= 1024`.
        let half = shift / 2;
        let m_lo = (normal_lo * pow2(-half)) * pow2(-(shift - half));
        let m = Self::new(m_hi, m_lo);
        let exp = shift as f64 - exp_offset as f64;

        // ln(self) = exp * ln(2) + ln(m). Carry the low parts of ln(2) and
        // ln(m) separately from the rounding errors in the main product and sum.
        let ln_m = Self::ln_mantissa(m);
        let main_product = Self::new_mul(exp, LN2.hi);
        let low_product = Self::new_mul(exp, LN2.lo);
        let sum = Self::new_add(main_product.hi, ln_m.hi);

        let rounding = Self::new_add(main_product.lo, sum.lo);
        let low_parts = Self::new_add(low_product.hi, ln_m.lo);
        let correction = Self::new_add(rounding.hi, low_parts.hi);
        let rest = correction.lo + (rounding.lo + low_parts.lo + low_product.lo);
        let result = Self::new_add(sum.hi, correction.hi);
        Self::new_add(result.hi, result.lo + rest)
    }

    /// Choose `center` as the nearest multiple of 1/32 to `m.hi`, then use
    /// `ln(m) = ln(center) + ln(m / center)`.
    const fn ln_mantissa(m: Self) -> Self {
        const DENOMINATOR: f64 = 32.0;

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounding 32 * value on [1/sqrt(2), sqrt(2)] gives 23 through 45"
        )]
        const fn numerator(value: f64) -> usize {
            (value * DENOMINATOR + 0.5) as usize
        }

        const FIRST: usize = numerator(core::f64::consts::FRAC_1_SQRT_2);
        const COUNT: usize = numerator(core::f64::consts::SQRT_2) - FIRST + 1;
        // Build the table at compile time. For these centers, |t| < 0.169,
        // so 20 terms leave a relative truncation error below 2^-107.
        static LN_CENTERS: [TwoFloat; COUNT] = {
            let mut logs = [TwoFloat::ZERO; COUNT];
            let mut i = 0;
            while i < COUNT {
                let center = TwoFloat::new((FIRST + i) as f64 / DENOMINATOR, 0.0);
                logs[i] = center.ln_ratio(TwoFloat::ONE, 20);
                i += 1;
            }
            logs
        };

        // At runtime, |m.hi - center| <= 1/64 gives |t| < 1/91. Eight terms
        // now leave a relative truncation error below 2^-108.
        let nearest = numerator(m.hi);
        let center = Self::new(nearest as f64 / DENOMINATOR, 0.0);
        LN_CENTERS[nearest - FIRST].add(m.ln_ratio(center, 8))
    }

    /// With `t = (self - center) / (self + center)`, expand
    /// `ln(self / center) = 2 * (t + t^3/3 + t^5/5 + ...)`.
    const fn ln_ratio(self, center: Self, terms: usize) -> Self {
        // Form 2*t directly so halving the smallest offset from 1 cannot erase it.
        let diff = self.sub(center);
        let twice_t = Self::new(2.0 * diff.hi, 2.0 * diff.lo).div(self.add(center));
        let t = Self::new(0.5 * twice_t.hi, 0.5 * twice_t.lo);
        let t2 = t.mul(t);

        // Work backwards. For both ranges the higher half contributes less
        // than 2^-55 relative to 2*t, so that half can use plain f64.
        let mut denom = 2 * terms - 1;
        let mut tail = 1.0 / denom as f64;
        denom -= 2;
        while denom > terms {
            tail = 1.0 / denom as f64 + t2.hi() * tail;
            denom -= 2;
        }
        let mut poly = Self::new(tail, 0.0);
        while denom >= 3 {
            poly = Self::new_div(1.0, denom as f64).add(t2.mul(poly));
            denom -= 2;
        }
        twice_t.add(twice_t.mul(t2).mul(poly))
    }
}

impl From<f64> for TwoFloat {
    #[inline]
    fn from(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }
}

impl From<usize> for TwoFloat {
    #[inline]
    fn from(value: usize) -> Self {
        // Both halves are exact in f64. Keep the bits lost when their sum rounds,
        // even when usize::MAX rounds up to 2^64.
        #[cold]
        fn split(value: usize) -> TwoFloat {
            const LOW_MASK: usize = usize::MAX >> (usize::BITS / 2);
            TwoFloat::new_add((value & !LOW_MASK) as f64, (value & LOW_MASK) as f64)
        }

        if value as u128 <= 1 << f64::MANTISSA_DIGITS {
            Self::from(value as f64)
        } else {
            split(value)
        }
    }
}

impl PartialOrd for TwoFloat {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            ord => ord,
        }
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        self.hi < other.hi || (self.hi <= other.hi && self.lo < other.lo)
    }

    #[inline]
    fn le(&self, other: &Self) -> bool {
        self.hi < other.hi || (self.hi <= other.hi && self.lo <= other.lo)
    }

    #[inline]
    fn gt(&self, other: &Self) -> bool {
        self.hi > other.hi || (self.hi >= other.hi && self.lo > other.lo)
    }

    #[inline]
    fn ge(&self, other: &Self) -> bool {
        self.hi > other.hi || (self.hi >= other.hi && self.lo >= other.lo)
    }
}

macro_rules! impl_scalar_comparisons {
    ($scalar:ty) => {
        impl PartialEq<$scalar> for TwoFloat {
            #[inline]
            fn eq(&self, other: &$scalar) -> bool {
                *self == Self::from(*other)
            }
        }

        impl PartialEq<TwoFloat> for $scalar {
            #[inline]
            fn eq(&self, other: &TwoFloat) -> bool {
                TwoFloat::from(*self) == *other
            }
        }

        impl PartialOrd<$scalar> for TwoFloat {
            #[inline]
            fn partial_cmp(&self, other: &$scalar) -> Option<Ordering> {
                self.partial_cmp(&Self::from(*other))
            }

            #[inline]
            fn lt(&self, other: &$scalar) -> bool {
                *self < Self::from(*other)
            }

            #[inline]
            fn le(&self, other: &$scalar) -> bool {
                *self <= Self::from(*other)
            }

            #[inline]
            fn gt(&self, other: &$scalar) -> bool {
                *self > Self::from(*other)
            }

            #[inline]
            fn ge(&self, other: &$scalar) -> bool {
                *self >= Self::from(*other)
            }
        }

        impl PartialOrd<TwoFloat> for $scalar {
            #[inline]
            fn partial_cmp(&self, other: &TwoFloat) -> Option<Ordering> {
                TwoFloat::from(*self).partial_cmp(other)
            }

            #[inline]
            fn lt(&self, other: &TwoFloat) -> bool {
                TwoFloat::from(*self) < *other
            }

            #[inline]
            fn le(&self, other: &TwoFloat) -> bool {
                TwoFloat::from(*self) <= *other
            }

            #[inline]
            fn gt(&self, other: &TwoFloat) -> bool {
                TwoFloat::from(*self) > *other
            }

            #[inline]
            fn ge(&self, other: &TwoFloat) -> bool {
                TwoFloat::from(*self) >= *other
            }
        }
    };
}

impl_scalar_comparisons!(f64);
impl_scalar_comparisons!(usize);

impl Neg for TwoFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::neg(self)
    }
}

impl Add for TwoFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}

impl Add<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        // `DWPlusFP` (Joldes, Muller & Popescu 2017, Algorithm 4,
        // https://doi.org/10.1145/3121432): with unit roundoff `u = 2^-53`,
        // relative error is at most `~2u^2` (~105 bits). Under cancellation
        // (`rhs ≈ -self.hi`), `self.hi + rhs` is exact by Sterbenz's lemma so
        // `sum.lo == 0.0` and `sum.lo + self.lo` loses no precision.
        let sum = Self::new_add(self.hi, rhs);
        Self::new_add(sum.hi, sum.lo + self.lo)
    }
}

impl Add<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn add(self, rhs: TwoFloat) -> TwoFloat {
        rhs + self
    }
}

impl Add<usize> for TwoFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: usize) -> Self {
        self + Self::from(rhs)
    }
}

impl Add<TwoFloat> for usize {
    type Output = TwoFloat;

    #[inline]
    fn add(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) + rhs
    }
}

impl Sub for TwoFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}

impl Sub<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

impl Sub<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn sub(self, rhs: TwoFloat) -> TwoFloat {
        -rhs + self
    }
}

impl Sub<usize> for TwoFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: usize) -> Self {
        self - Self::from(rhs)
    }
}

impl Sub<TwoFloat> for usize {
    type Output = TwoFloat;

    #[inline]
    fn sub(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) - rhs
    }
}

impl Mul for TwoFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let product = Self::new_mul_with_fma(self.hi, rhs.hi);
        let low = fma(self.hi, rhs.lo, product.lo)
            .and_then(|acc| fma(self.lo, rhs.hi, acc))
            .unwrap_or(product.lo + self.hi * rhs.lo + self.lo * rhs.hi);
        Self::new_add(product.hi, low)
    }
}

impl Mul<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let product = Self::new_mul_with_fma(self.hi, rhs);
        let low = fma(self.lo, rhs, product.lo).unwrap_or(product.lo + self.lo * rhs);
        Self::new_add(product.hi, low)
    }
}

impl Mul<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn mul(self, rhs: TwoFloat) -> TwoFloat {
        rhs * self
    }
}

impl Mul<usize> for TwoFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: usize) -> Self {
        self * Self::from(rhs)
    }
}

impl Mul<TwoFloat> for usize {
    type Output = TwoFloat;

    #[inline]
    fn mul(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) * rhs
    }
}

impl Div for TwoFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::new(q, 0.0);
        }
        let remainder = fma(-q, rhs.hi, self.hi)
            .and_then(|high_rem| fma(-q, rhs.lo, high_rem + self.lo))
            .unwrap_or_else(|| {
                let product = Self::new_mul(q, rhs.hi);
                (self.hi - product.hi) - product.lo + self.lo - q * rhs.lo
            });
        Self::new_add(q, remainder / rhs.hi)
    }
}

impl Div<f64> for TwoFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        let q = self.hi / rhs;
        if q.abs() < f64::MIN_POSITIVE || !q.is_finite() {
            return Self::from(q);
        }
        let high_rem = fma(-q, rhs, self.hi).unwrap_or_else(|| {
            let product = Self::new_mul(q, rhs);
            (self.hi - product.hi) - product.lo
        });
        Self::new_add(q, (high_rem + self.lo) / rhs)
    }
}

impl Div<TwoFloat> for f64 {
    type Output = TwoFloat;

    #[inline]
    fn div(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) / rhs
    }
}

impl Div<usize> for TwoFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: usize) -> Self {
        self / Self::from(rhs)
    }
}

impl Div<TwoFloat> for usize {
    type Output = TwoFloat;

    #[inline]
    fn div(self, rhs: TwoFloat) -> TwoFloat {
        TwoFloat::from(self) / rhs
    }
}

macro_rules! impl_assign {
    ($rhs:ty) => {
        impl AddAssign<$rhs> for TwoFloat {
            #[inline]
            fn add_assign(&mut self, rhs: $rhs) {
                *self = *self + rhs;
            }
        }

        impl SubAssign<$rhs> for TwoFloat {
            #[inline]
            fn sub_assign(&mut self, rhs: $rhs) {
                *self = *self - rhs;
            }
        }

        impl MulAssign<$rhs> for TwoFloat {
            #[inline]
            fn mul_assign(&mut self, rhs: $rhs) {
                *self = *self * rhs;
            }
        }

        impl DivAssign<$rhs> for TwoFloat {
            #[inline]
            fn div_assign(&mut self, rhs: $rhs) {
                *self = *self / rhs;
            }
        }
    };
}

impl_assign!(TwoFloat);
impl_assign!(f64);
impl_assign!(usize);

#[cfg(test)]
mod tests {
    use super::TwoFloat;

    #[test]
    fn usize_arithmetic_preserves_operand_order_and_residuals() {
        let half = TwoFloat::from(0.5);
        let n = usize::MAX;
        let count = TwoFloat::from(n);
        assert_eq!(count, n);
        assert_eq!(n, count);
        assert_eq!(half + n, n + half);
        assert_eq!(n - half, -(half - n));
        assert_eq!(half * n, n * half);
        assert_eq!(n / half, count * 2.0);
        assert_eq!(half / 2_usize, 0.25);

        let mut value = half;
        value += n;
        assert!(value > n);
        value -= n;
        assert_eq!(value, half);
        value *= n;
        assert_eq!(value, count / 2.0);
        value /= n;
        assert_eq!(value, half);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn usize_conversion_keeps_both_signs_of_the_rounding_error() {
        let limit = 1_usize << f64::MANTISSA_DIGITS;
        assert_eq!(TwoFloat::from(limit + 1) - limit, 1.0);
        assert_eq!(TwoFloat::from(limit + 3) - (limit + 4), -1.0);
        let max = TwoFloat::from(usize::MAX);
        assert_eq!(max.hi().to_bits(), 2.0_f64.powi(64).to_bits());
        assert_eq!(max.lo().to_bits(), (-1.0_f64).to_bits());
    }

    #[test]
    fn arithmetic_preserves_rounding_residuals() {
        assert_eq!(TwoFloat::default(), TwoFloat::ZERO);

        let sum = TwoFloat::new_add(1.0, 1e-20);
        assert_eq!(sum.hi().to_bits(), 1.0_f64.to_bits());
        assert_eq!(sum.lo().to_bits(), 1e-20_f64.to_bits());
        assert_eq!((sum - 1.0).hi().to_bits(), 1e-20_f64.to_bits());
        assert_eq!(1.0 - sum, -1e-20);
        assert_eq!(2.0 * sum, TwoFloat::new(2.0, 2e-20));
        assert_eq!(sum / 2.0, TwoFloat::new(0.5, 5e-21));
        assert_eq!(1.0 / sum, TwoFloat::new(1.0, -1e-20));

        let prod = TwoFloat::new_mul_with_fma(0.3, 10.0);
        assert_eq!(prod, TwoFloat::new_mul(0.3, 10.0));
        assert!(prod < 3.0);
        assert!(3.0 > prod);
        assert_eq!(TwoFloat::from(3.0), 3.0);
        assert!(PartialEq::eq(&3.0, &TwoFloat::from(3.0)));

        // Truncating bit-mask splits leave 27-bit low halves whose product needs
        // 54 bits and rounds; Veltkamp's split keeps `|lo| <= 2^26` so `lo * lo` is exact.
        let low_heavy = f64::from_bits(1.0_f64.to_bits() | ((1_u64 << 27) - 1));
        let sq = TwoFloat::new_mul(low_heavy, low_heavy);
        assert_eq!(sq, TwoFloat::new_mul_with_fma(low_heavy, low_heavy));
        // `(1 + (2^27 - 1) * 2^-52)^2 = 1 + (2^28 - 2) * 2^-52 + (2^27 - 1)^2 * 2^-104`.
        // The high f64 holds `1 + (2^28 - 2) * 2^-52 + 2^2 * 2^-52`; exact `lo` ends in `+1 * 2^-104`.
        assert_eq!(
            sq.lo().to_bits(),
            (-2.0_f64.powi(-76) + 2.0_f64.powi(-104)).to_bits()
        );

        let third = TwoFloat::new_div(1.0, 3.0);
        assert_eq!(third, TwoFloat::new_div_with_fma(1.0, 3.0));
        assert_eq!((third * 3.0).hi().to_bits(), 1.0_f64.to_bits());

        let neg_third = TwoFloat::new_div(-1.0, 3.0);
        assert_eq!(neg_third, TwoFloat::new_div_with_fma(-1.0, 3.0));
        assert_eq!((neg_third * 3.0).hi().to_bits(), (-1.0_f64).to_bits());

        let mut acc = TwoFloat::default();
        acc += 1.0;
        acc += TwoFloat::from(1e-20);
        acc -= 1.0;
        assert_eq!(acc.hi().to_bits(), 1e-20_f64.to_bits());
        acc *= 3.0;
        acc /= TwoFloat::from(3.0);
        acc -= TwoFloat::from(1e-20);
        assert_eq!(acc.hi().to_bits(), 0.0_f64.to_bits());
        let mut scaled = TwoFloat::from(1.0);
        scaled /= 3.0;
        scaled *= TwoFloat::from(3.0);
        assert_eq!(scaled.hi().to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn ordering_matches_partial_cmp_for_residuals_and_nans() {
        use core::cmp::Ordering;

        fn assert_order_consistent<A: Copy + PartialOrd<B>, B: Copy>(
            lhs: A,
            rhs: B,
            expected: Option<Ordering>,
        ) {
            assert_eq!(lhs.partial_cmp(&rhs), expected);
            assert_eq!(lhs.lt(&rhs), expected == Some(Ordering::Less));
            assert_eq!(
                lhs.le(&rhs),
                matches!(expected, Some(Ordering::Less | Ordering::Equal))
            );
            assert_eq!(lhs.gt(&rhs), expected == Some(Ordering::Greater));
            assert_eq!(
                lhs.ge(&rhs),
                matches!(expected, Some(Ordering::Greater | Ordering::Equal))
            );
        }

        let below = TwoFloat::new(1.0, -1e-20);
        let exact = TwoFloat::from(1.0);
        let above = TwoFloat::new(1.0, 1e-20);
        let nan = TwoFloat::from(f64::NAN);
        let f64_nan = f64::NAN;

        assert_order_consistent(below, exact, Some(Ordering::Less));
        assert_order_consistent(above, exact, Some(Ordering::Greater));
        assert_order_consistent(exact, exact, Some(Ordering::Equal));
        assert_order_consistent(TwoFloat::from(-0.0), TwoFloat::ZERO, Some(Ordering::Equal));

        assert_order_consistent(below, 1.0, Some(Ordering::Less));
        assert_order_consistent(above, 1.0, Some(Ordering::Greater));
        assert_order_consistent(exact, 1.0, Some(Ordering::Equal));
        assert_order_consistent(1.0, below, Some(Ordering::Greater));
        assert_order_consistent(1.0, above, Some(Ordering::Less));
        assert_order_consistent(1.0, exact, Some(Ordering::Equal));

        assert_order_consistent(below, 1_usize, Some(Ordering::Less));
        assert_order_consistent(1_usize, above, Some(Ordering::Less));
        assert_order_consistent(exact, 1_usize, Some(Ordering::Equal));
        assert_order_consistent(1_usize, exact, Some(Ordering::Equal));
        assert_order_consistent(nan, 1_usize, None);
        assert_order_consistent(1_usize, nan, None);

        assert_order_consistent(nan, exact, None);
        assert_order_consistent(exact, nan, None);
        assert_order_consistent(nan, nan, None);
        assert_order_consistent(nan, 1.0, None);
        assert_order_consistent(1.0, nan, None);
        assert_order_consistent(exact, f64_nan, None);
        assert_order_consistent(f64_nan, exact, None);
    }

    #[test]
    fn ln_matches_reference_values_and_special_cases() {
        const LN_TEN: TwoFloat = TwoFloat::new(10.0, 0.0).ln();

        assert_eq!(TwoFloat::from(1.0).ln().hi().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            TwoFloat::from(2.0).ln().hi().to_bits(),
            core::f64::consts::LN_2.to_bits()
        );
        assert_eq!(LN_TEN.hi().to_bits(), core::f64::consts::LN_10.to_bits());
        assert_eq!(LN_TEN, TwoFloat::from(core::hint::black_box(10.0)).ln());
        // Verify full double-double (~104+ bit) precision near the worst-case
        // `m ≈ sqrt(2)` and `m ≈ sqrt(2)/2` reduction boundaries.
        for (x, want_hi, want_lo) in [
            (
                1.4_f64,
                0.336_472_236_621_212_9,
                -2.749_511_929_341_821_2e-17,
            ),
            (0.71, -0.342_490_308_946_776, 1.525_540_794_718_348_7e-17),
            (10.0, core::f64::consts::LN_10, -2.170_756_223_382_249_4e-16),
        ] {
            let got = TwoFloat::from(x).ln();
            let want = TwoFloat::new(want_hi, want_lo);
            let rel_err = (got - want).hi().abs() / want_hi.abs();
            assert!(rel_err < 1e-30, "x={x}: rel_err={rel_err:.3e}");
        }

        // Verify `self.lo` is preserved even right next to `1.0` and on
        // double-double fractions like `1/3`.
        let near_one = TwoFloat::new_add(1.0, 1e-20);
        assert!((near_one.ln().hi() - 1e-20).abs() <= 1e-35);
        let ln_third_plus_three = TwoFloat::new_div(1.0, 3.0).ln() + TwoFloat::from(3.0).ln();
        assert!(ln_third_plus_three.hi().abs() < 1e-30);

        // `ln(2^-1074) = -1074 * ln(2)`.
        let subnormal_ln = TwoFloat::from(f64::from_bits(1)).ln();
        let expected_sub = -1074.0 * TwoFloat::from(2.0).ln();
        assert_eq!(subnormal_ln.hi().to_bits(), expected_sub.hi().to_bits());

        assert_eq!(
            TwoFloat::from(0.0).ln().hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-0.0).ln().hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(f64::INFINITY).ln().hi().to_bits(),
            f64::INFINITY.to_bits()
        );
        assert!(TwoFloat::from(-1.0).ln().hi().is_nan());
        assert!(TwoFloat::from(f64::NAN).ln().hi().is_nan());
    }

    #[test]
    fn ln_preserves_the_smallest_offsets_from_one() {
        let smallest = f64::from_bits(1);
        for offset in [smallest, -smallest] {
            let x = TwoFloat::new_add(1.0, offset);
            assert_eq!(x.ln(), TwoFloat::from(offset));
        }
    }

    #[test]
    fn ln_is_accurate_across_a_change_of_center() {
        // 47/64 is halfway between 23/32 and 24/32. The references are
        // 256-bit MPFR logarithms split into the nearest f64 and its residual.
        let midpoint = 47.0_f64 / 64.0;
        for (x, hi, lo) in [
            (
                f64::from_bits(midpoint.to_bits() - 1),
                -0.308_735_481_649_613_4,
                -2.395_781_693_320_863_5e-17,
            ),
            (
                midpoint,
                -0.308_735_481_649_613_3,
                1.619_918_608_514_810_2e-17,
            ),
            (
                f64::from_bits(midpoint.to_bits() + 1),
                -0.308_735_481_649_613_1,
                8.450_378_722_469_903e-19,
            ),
        ] {
            let got = TwoFloat::from(x).ln();
            let error = (got - TwoFloat::new(hi, lo)).hi().abs();
            assert!(error < hi.abs() * 5e-32, "x={x}, error={error:e}");
        }
    }

    #[test]
    fn ln_keeps_the_correction_when_adding_the_exponent() {
        // At 2932, rounding 12 * ln(2) before adding ln(2932 / 4096)
        // loses part of the correction. Reference computed with 256-bit MPFR.
        let expected = TwoFloat::new(7.983_440_063_006_542, 3.546_267_626_854_826e-17);
        let got = TwoFloat::from(2932.0).ln();
        let error = (got - expected).hi().abs();
        assert!(error < expected.hi() * 1e-32, "error={error:e}");
    }

    #[test]
    fn powi_preserves_precision_and_special_cases() {
        const CUBE_THIRD: TwoFloat = TwoFloat::new_div(1.0, 3.0).powi(3);
        let want_1_27 = TwoFloat::new_div(1.0, 27.0);
        assert!((CUBE_THIRD - want_1_27).hi().abs() < 1e-31);

        let inv_cube = TwoFloat::from(3.0).powi(-3);
        assert!((inv_cube - want_1_27).hi().abs() < 1e-31);

        // `(1 + 1e-20)^3 = 1 + 3e-20 + O(1e-40)` keeps the low residual.
        let near_one = TwoFloat::new_add(1.0, 1e-20).powi(3);
        assert!(((near_one - 1.0).hi() - 3e-20).abs() <= 1e-35);

        // Zero exponent always yields +1.0, even for 0, NaN, and infinity.
        for x in [0.0, -0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(TwoFloat::from(x).powi(0).hi().to_bits(), 1.0_f64.to_bits());
        }

        // Signed zeros, infinities, overflow, underflow, and `i32::MIN`.
        assert_eq!(
            TwoFloat::from(-0.0).powi(3).hi().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            TwoFloat::from(-0.0).powi(2).hi().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-0.0).powi(-3).hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-0.0).powi(-2).hi().to_bits(),
            f64::INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-1e200).powi(3).hi().to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            TwoFloat::from(-1e-200).powi(3).hi().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            TwoFloat::from(-1.0).powi(i32::MIN).hi().to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            TwoFloat::from(2.0).powi(i32::MIN).hi().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            TwoFloat::from(0.5).powi(i32::MIN).hi().to_bits(),
            f64::INFINITY.to_bits()
        );
        assert!(TwoFloat::from(f64::NAN).powi(2).hi().is_nan());
    }
}
