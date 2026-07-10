//! Sample naming types.
//!
//! `WebDataset` readers group tar members by splitting an archive entry name
//! into a sample key and a field suffix. These newtypes keep that boundary
//! explicit before raw bytes or decoded values are introduced.

use std::fmt::{self, Display};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::{Error, Result};
use std::collections::BTreeMap;

const EMPTY: &str = "must not be empty";
const NUL: &str = "must not contain a NUL byte";
const PATH_SEPARATOR: &str = "must not contain a path separator";

/// A grouped raw `WebDataset` sample.
///
/// Samples contain a stable sample key, the source shard URL, optional local
/// path metadata, and raw byte fields keyed by suffix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Sample {
    key: SampleKey,
    url: String,
    local_path: Option<PathBuf>,
    fields: BTreeMap<Suffix, Vec<u8>>,
}

impl Sample {
    pub(crate) fn new(key: SampleKey, url: String, local_path: Option<PathBuf>) -> Self {
        Self {
            key,
            url,
            local_path,
            fields: BTreeMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, suffix: Suffix, data: Vec<u8>) -> Result<()> {
        if self.fields.contains_key(&suffix) {
            return Err(Error::duplicate_suffix(self.key.as_str(), suffix.as_str()));
        }

        self.fields.insert(suffix, data);
        Ok(())
    }

    pub(crate) fn empty_like(&self) -> Self {
        Self::new(self.key.clone(), self.url.clone(), self.local_path.clone())
    }

    pub(crate) fn field_cloned(&self, suffix: &Suffix) -> Option<Vec<u8>> {
        self.fields.get(suffix).cloned()
    }

    /// Returns the sample key.
    #[must_use]
    pub fn key(&self) -> &SampleKey {
        &self.key
    }

    /// Returns the source URL for this sample.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the local cache path when one is known.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }

    /// Returns the number of raw fields in this sample.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns whether this sample has no raw fields.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Returns a raw field by suffix.
    #[must_use]
    pub fn field(&self, suffix: &Suffix) -> Option<&[u8]> {
        self.fields.get(suffix).map(Vec::as_slice)
    }

    /// Iterates over suffixes and raw bytes in deterministic suffix order.
    pub fn fields(&self) -> impl Iterator<Item = (&Suffix, &[u8])> {
        self.fields
            .iter()
            .map(|(suffix, data)| (suffix, data.as_slice()))
    }

    /// Iterates over the suffixes present in this sample.
    pub fn suffixes(&self) -> impl Iterator<Item = &Suffix> {
        self.fields.keys()
    }
}

/// Identifies a sample within a shard.
///
/// Keys may contain path components because Python `WebDataset` commonly writes
/// keys such as `class/image0001`. They must be non-empty and contain no NUL
/// bytes.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SampleKey(Box<str>);

impl SampleKey {
    /// Creates a sample key after validating basic archive-name invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidKey`] if `value` is empty or contains a NUL
    /// byte.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        validate_key(&value)?;
        Ok(Self(value.into_boxed_str()))
    }

    /// Returns this key as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Display for SampleKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SampleKey {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Self::new(value)
    }
}

impl TryFrom<&str> for SampleKey {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        Self::new(value)
    }
}

impl TryFrom<String> for SampleKey {
    type Error = Error;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

/// Identifies a field within a sample.
///
/// Suffixes are stored without a leading dot. They must be non-empty and must
/// not contain path separators or NUL bytes.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Suffix(Box<str>);

impl Suffix {
    /// Creates a field suffix after validating archive-name invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSuffix`] if `value` is empty, contains a path
    /// separator, or contains a NUL byte.
    pub fn new(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        validate_suffix(&value)?;
        Ok(Self(value.into_boxed_str()))
    }

    /// Returns this suffix as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Display for Suffix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Suffix {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Self::new(value)
    }
}

impl TryFrom<&str> for Suffix {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        Self::new(value)
    }
}

impl TryFrom<String> for Suffix {
    type Error = Error;

    fn try_from(value: String) -> Result<Self> {
        Self::new(value)
    }
}

fn validate_key(value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::invalid_key(value, EMPTY));
    }

    if value.contains('\0') {
        return Err(Error::invalid_key(value, NUL));
    }

    Ok(())
}

fn validate_suffix(value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::invalid_suffix(value, EMPTY));
    }

    if value.contains(['/', '\\']) {
        return Err(Error::invalid_suffix(value, PATH_SEPARATOR));
    }

    if value.contains('\0') {
        return Err(Error::invalid_suffix(value, NUL));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SampleKey, Suffix};

    #[test]
    fn sample_key_accepts_paths() {
        let key = SampleKey::new("class/image0001").expect("valid key");

        assert_eq!(key.as_str(), "class/image0001");
    }

    #[test]
    fn sample_key_rejects_empty_values() {
        let error = SampleKey::new("").expect_err("empty keys are invalid");

        assert_eq!(
            error.to_string(),
            "invalid sample key ``: must not be empty"
        );
    }

    #[test]
    fn suffix_rejects_path_separators() {
        let error = Suffix::new("nested/jpg").expect_err("suffixes are fields");

        assert_eq!(
            error.to_string(),
            "invalid suffix `nested/jpg`: must not contain a path separator"
        );
    }
}
