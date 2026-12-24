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
}
