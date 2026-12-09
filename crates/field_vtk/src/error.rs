//! Error types for `field_vtk`.

use std::fmt;
use std::io;

/// Result alias using [`VtkError`].
pub type Result<T> = std::result::Result<T, VtkError>;

/// Errors produced when building, writing, parsing, or sampling VTK datasets
/// and diagnostic outputs.
#[derive(Debug)]
pub enum VtkError {
    /// Underlying I/O error.
    Io(io::Error),
    /// A data array length did not match the mesh/cloud element count.
    DimensionMismatch {
        /// Human-readable description of what was being validated.
        context: String,
        /// Expected number of tuples (cells, points, lines, etc.).
        expected: usize,
        /// Actual number of tuples supplied.
        actual: usize,
    },
    /// Invalid grid geometry (non-positive spacing, zero dimensions, etc.).
    InvalidGeometry(String),
    /// Invalid VTK extent (e.g. `x0 > x1` or piece outside whole extent).
    InvalidExtent(String),
    /// Malformed VTK XML, base64, or appended binary payload.
    ParseError(String),
    /// Invalid or empty configuration (e.g. zero probe samples).
    InvalidConfig(String),
}

impl fmt::Display for VtkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected} tuples, got {actual}"
            ),
            Self::InvalidGeometry(msg) => write!(f, "invalid geometry: {msg}"),
            Self::InvalidExtent(msg) => write!(f, "invalid extent: {msg}"),
            Self::ParseError(msg) => write!(f, "VTK parse error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
        }
    }
}

impl std::error::Error for VtkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for VtkError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
