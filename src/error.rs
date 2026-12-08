//! Error types for `procr`.

use numr::dtype::DType;
use thiserror::Error;

/// Result type returned by `procr` process models and utilities.
pub type Result<T> = std::result::Result<T, ProcessError>;

/// Errors produced by `procr` process models.
#[derive(Debug, Error)]
pub enum ProcessError {
    /// Invalid physical, stoichiometric, or kinetic parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),

    /// Invalid physical state value (for example, negative concentration or non-finite input).
    #[error("invalid state: {0}")]
    InvalidState(&'static str),

    /// Tensor dtype is not supported by this process model (expected `F64` or `F32`).
    #[error("unsupported tensor dtype: {0:?} (expected F64 or F32)")]
    UnsupportedDType(DType),

    /// Tensor shape or dtype mismatch between operands.
    #[error("tensor shape/dtype mismatch: {0}")]
    ShapeMismatch(&'static str),

    /// Tensor or matrix operation failed in `numr`.
    #[error("tensor operation error: {0}")]
    TensorOp(String),

    /// Non-finite numerical output encountered during evaluation.
    #[error("numerical error: {0}")]
    Numeric(&'static str),
}
