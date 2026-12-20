//! Error type shared by every decoder module.

/// Everything that can go wrong while parsing a PGEN file. Malformed input must surface
/// as one of these, never as a panic.
#[derive(Debug, thiserror::Error)]
pub enum PgenError {
    #[error("truncated {what} at byte {offset}")]
    Truncated { what: &'static str, offset: u64 },
    #[error("invalid {what}: {detail}")]
    Invalid { what: &'static str, detail: String },
    #[error("unsupported {what}: {detail}")]
    Unsupported { what: &'static str, detail: String },
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, PgenError>;
