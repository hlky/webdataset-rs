//! Error types for `WebDataset` operations.

use std::error::Error as StdError;
use std::fmt::{self, Display};
use std::io;

/// The error type returned by this crate.
///
/// Variants are intentionally focused on observable library failures rather
/// than internal implementation details.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A sample key did not satisfy `WebDataset` naming rules.
    InvalidKey {
        /// The rejected key.
        value: String,
        /// The validation rule that failed.
        reason: &'static str,
    },

    /// A sample field suffix did not satisfy `WebDataset` naming rules.
    InvalidSuffix {
        /// The rejected suffix.
        value: String,
        /// The validation rule that failed.
        reason: &'static str,
    },

    /// A brace expression could not be expanded.
    InvalidBrace {
        /// The rejected expression.
        expression: String,
        /// The validation rule that failed.
        reason: &'static str,
    },

    /// An environment substitution could not be resolved.
    MissingEnvironment {
        /// The missing environment variable name.
        name: String,
    },

    /// A URL scheme is recognized but not enabled for this build.
    UnsupportedUrl {
        /// The rejected URL.
        url: String,
        /// The URL scheme or URL kind.
        scheme: String,
    },

    /// A sample contained the same suffix more than once.
    DuplicateSuffix {
        /// The sample key being grouped.
        key: String,
        /// The duplicate suffix.
        suffix: String,
    },

    /// A requested sample field was not present.
    MissingField {
        /// The sample key being transformed.
        key: String,
        /// The requested field alternatives.
        fields: Vec<String>,
    },

    /// A pattern matched more fields than allowed.
    DuplicateMatch {
        /// The sample key being transformed.
        key: String,
        /// The pattern that matched multiple fields.
        pattern: String,
    },

    /// A configuration value is invalid.
    InvalidConfig {
        /// The configuration problem.
        message: String,
    },

    /// A field value could not be encoded.
    Encode {
        /// The field being encoded.
        field: String,
        /// The encoding problem.
        message: String,
    },

    /// An HTTP request failed.
    Http {
        /// The URL being requested.
        url: String,
        /// The HTTP failure.
        message: String,
    },

    /// A downloaded cache file failed validation.
    Validation {
        /// The path that failed validation.
        path: String,
        /// The validation failure.
        message: String,
    },

    /// A field could not be decoded.
    Decode {
        /// The sample key being decoded, when known.
        key: Option<String>,
        /// The field being decoded.
        field: String,
        /// The decoding failure.
        message: String,
    },

    /// An I/O operation failed.
    Io {
        /// The operation being attempted.
        context: &'static str,
        /// The underlying I/O error.
        source: io::Error,
    },
}

impl Error {
    pub(crate) fn invalid_key(value: impl Into<String>, reason: &'static str) -> Self {
        Self::InvalidKey {
            value: value.into(),
            reason,
        }
    }

    pub(crate) fn invalid_suffix(value: impl Into<String>, reason: &'static str) -> Self {
        Self::InvalidSuffix {
            value: value.into(),
            reason,
        }
    }

    pub(crate) fn invalid_brace(expression: impl Into<String>, reason: &'static str) -> Self {
        Self::InvalidBrace {
            expression: expression.into(),
            reason,
        }
    }

    pub(crate) fn missing_environment(name: impl Into<String>) -> Self {
        Self::MissingEnvironment { name: name.into() }
    }

    pub(crate) fn unsupported_url(url: impl Into<String>, scheme: impl Into<String>) -> Self {
        Self::UnsupportedUrl {
            url: url.into(),
            scheme: scheme.into(),
        }
    }

    pub(crate) fn duplicate_suffix(key: impl Into<String>, suffix: impl Into<String>) -> Self {
        Self::DuplicateSuffix {
            key: key.into(),
            suffix: suffix.into(),
        }
    }

    pub(crate) fn missing_field(key: impl Into<String>, fields: Vec<String>) -> Self {
        Self::MissingField {
            key: key.into(),
            fields,
        }
    }

    pub(crate) fn duplicate_match(key: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self::DuplicateMatch {
            key: key.into(),
            pattern: pattern.into(),
        }
    }

    pub(crate) fn invalid_config(message: impl Into<String>) -> Self {
        Self::InvalidConfig {
            message: message.into(),
        }
    }

    pub(crate) fn encode(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Encode {
            field: field.into(),
            message: message.into(),
        }
    }

    #[cfg(feature = "http")]
    pub(crate) fn http(url: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Http {
            url: url.into(),
            message: message.into(),
        }
    }

    pub(crate) fn validation(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Validation {
            path: path.into(),
            message: message.into(),
        }
    }

    pub(crate) fn decode(
        key: Option<impl Into<String>>,
        field: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::Decode {
            key: key.map(Into::into),
            field: field.into(),
            message: message.into(),
        }
    }

    /// Creates an error from an I/O failure.
    #[must_use]
    pub fn io(context: &'static str, source: io::Error) -> Self {
        Self::Io { context, source }
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey { value, reason } => {
                write!(f, "invalid sample key `{value}`: {reason}")
            }
            Self::InvalidSuffix { value, reason } => {
                write!(f, "invalid suffix `{value}`: {reason}")
            }
            Self::InvalidBrace { expression, reason } => {
                write!(f, "invalid brace expression `{expression}`: {reason}")
            }
            Self::MissingEnvironment { name } => {
                write!(f, "missing environment variable `{name}`")
            }
            Self::UnsupportedUrl { url, scheme } => {
                write!(f, "unsupported URL scheme `{scheme}` for `{url}`")
            }
            Self::DuplicateSuffix { key, suffix } => {
                write!(f, "duplicate suffix `{suffix}` in sample `{key}`")
            }
            Self::MissingField { key, fields } => {
                write!(f, "missing fields {fields:?} in sample `{key}`")
            }
            Self::DuplicateMatch { key, pattern } => {
                write!(f, "multiple fields in sample `{key}` match `{pattern}`")
            }
            Self::InvalidConfig { message } => f.write_str(message),
            Self::Encode { field, message } => {
                write!(f, "failed to encode field `{field}`: {message}")
            }
            Self::Http { url, message } => write!(f, "HTTP request failed for `{url}`: {message}"),
            Self::Validation { path, message } => {
                write!(f, "cache validation failed for `{path}`: {message}")
            }
            Self::Decode {
                key,
                field,
                message,
            } => match key {
                Some(key) => write!(
                    f,
                    "failed to decode field `{field}` in sample `{key}`: {message}"
                ),
                None => write!(f, "failed to decode field `{field}`: {message}"),
            },
            Self::Io { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Decode { .. }
            | Self::DuplicateSuffix { .. }
            | Self::DuplicateMatch { .. }
            | Self::Encode { .. }
            | Self::Http { .. }
            | Self::InvalidBrace { .. }
            | Self::InvalidConfig { .. }
            | Self::InvalidKey { .. }
            | Self::InvalidSuffix { .. }
            | Self::MissingField { .. }
            | Self::MissingEnvironment { .. }
            | Self::UnsupportedUrl { .. }
            | Self::Validation { .. } => None,
        }
    }
}

/// A result type using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
