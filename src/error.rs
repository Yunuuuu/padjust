use alloc::string::String;
use thiserror::Error;

/// Error returned by `padjust` operations.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum Error {
    /// A non-`NaN` p-value fell outside `[0.0, 1.0]` (including `±inf`).
    #[error("p-value at index {index} ({value}) must be in [0.0, 1.0]")]
    InvalidPValue {
        /// Zero-based position of the first invalid p-value in the input.
        index: usize,
        /// The invalid value encountered.
        value: f64,
    },

    /// The comparison count `n` was smaller than the non-`NaN` p-value count.
    #[error("comparison count ({n}) must be at least the number of non-NaN p-values ({min_n})")]
    InvalidCount {
        /// Supplied comparison count `n`.
        n: usize,
        /// Number of non-`NaN` p-values in the input.
        min_n: usize,
    },

    /// Parsing a [`Method`](crate::Method) from a string failed.
    #[error("unknown p-value adjustment method: {input:?}")]
    ParseMethod {
        /// Unrecognized method string.
        input: String,
    },

    /// A [`Pi0::lambda`](crate::Pi0::lambda) threshold fell outside `[0.0, 1.0)`.
    #[error("q-value lambda ({value}) must be in [0.0, 1.0)")]
    InvalidLambda {
        /// The invalid lambda threshold supplied.
        value: f64,
    },

    /// A [`Pi0::fixed`](crate::Pi0::fixed) value fell outside `(0.0, 1.0]`.
    #[error("q-value pi0 ({value}) must be in (0.0, 1.0]")]
    InvalidPi0 {
        /// The invalid pi0 proportion supplied.
        value: f64,
    },

    /// An [`Alpha::new`](crate::Alpha::new) significance level fell outside
    /// `(0.0, 1.0)`.
    #[error("significance level alpha ({value}) must be in (0.0, 1.0)")]
    InvalidAlpha {
        /// The invalid significance level supplied.
        value: f64,
    },
}

#[cfg(test)]
mod tests {
    use alloc::borrow::ToOwned;
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn error_variants_format_actionable_messages_and_implement_error() {
        let cases: &[(Error, &str)] = &[
            (
                Error::InvalidPValue {
                    index: 1,
                    value: 1.5,
                },
                "p-value at index 1 (1.5) must be in [0.0, 1.0]",
            ),
            (
                Error::InvalidCount { n: 2, min_n: 3 },
                "comparison count (2) must be at least the number of non-NaN p-values (3)",
            ),
            (
                Error::ParseMethod {
                    input: "unknown".to_owned(),
                },
                "unknown p-value adjustment method: \"unknown\"",
            ),
            (
                Error::InvalidLambda { value: 1.0 },
                "q-value lambda (1) must be in [0.0, 1.0)",
            ),
            (
                Error::InvalidPi0 { value: 0.0 },
                "q-value pi0 (0) must be in (0.0, 1.0]",
            ),
            (
                Error::InvalidAlpha { value: 1.0 },
                "significance level alpha (1) must be in (0.0, 1.0)",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), *expected);
            let _: &dyn core::error::Error = err;
        }
    }
}
