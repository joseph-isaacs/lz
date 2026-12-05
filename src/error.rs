// SPDX-License-Identifier: Apache-2.0

//! Error and result types for the `lz` crate.

use core::fmt;

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

/// Error returned by compression, decompression, and validation routines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    /// Creates an error with the given message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<pivco::Error> for Error {
    fn from(err: pivco::Error) -> Self {
        Self {
            message: err.to_string(),
        }
    }
}

macro_rules! lz_err {
    ($($arg:tt)*) => {
        $crate::error::Error::new(format!($($arg)*))
    };
}

#[allow(unused_macros)]
macro_rules! lz_bail {
    ($($arg:tt)*) => {
        return Err($crate::error::lz_err!($($arg)*))
    };
}

macro_rules! lz_ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            return Err($crate::error::lz_err!($($arg)*));
        }
    };
}

macro_rules! lz_ensure_eq {
    ($left:expr, $right:expr, $($arg:tt)*) => {
        if $left != $right {
            return Err($crate::error::lz_err!($($arg)*));
        }
    };
}

pub(crate) use lz_ensure;
pub(crate) use lz_ensure_eq;
pub(crate) use lz_err;
