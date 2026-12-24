use alloc::string::String;
use thiserror::Error;

/// Error type returned by `padjust` operations.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum Error {
    /// A non-`NaN` p-value fell outside `[0.0, 1.0]` (including `±inf`).
    #[error("p-value at index {index} ({value}) must be in [0.0, 1.0]")]
    InvalidPValue {
        /// Zero-based index of the first invalid p-value in the input slice.
        index: usize,
        /// The invalid value encountered.
        value: f64,
    },

    /// The requested comparison count `n` was smaller than the number of
    /// non-`NaN` p-values in the input.
    #[error("comparison count ({n}) must be at least the number of non-NaN p-values ({min_n})")]
    InvalidCount {
        /// The invalid comparison count `n` that was supplied.
        n: usize,
        /// The minimum valid comparison count (the number of non-`NaN`
        /// p-values in the input).
        min_n: usize,
    },

    /// Parsing a [`Method`](crate::Method) from a string failed.
    #[error("unknown p-value adjustment method: {input:?}")]
    ParseMethod {
        /// The unrecognized method string.
        input: String,
    },
}
