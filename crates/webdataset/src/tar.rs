//! Tar stream reading and sample grouping.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

#[cfg(feature = "bzip2")]
use bzip2::read::BzDecoder;
#[cfg(feature = "gzip")]
use flate2::read::GzDecoder;
#[cfg(feature = "xz")]
use xz2::read::XzDecoder;

use crate::cache::OpenedStream;
use crate::sample::{Sample, SampleKey, Suffix};
use crate::shard::open_read;
use crate::{Error, Result};

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const BZIP2_MAGIC: [u8; 3] = *b"BZh";
const XZ_MAGIC: [u8; 6] = [0xfd, b'7', b'z', b'X', b'Z', 0x00];

/// A regular tar entry selected from a shard.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TarEntry {
    name: String,
    data: Vec<u8>,
    source_url: String,
    local_path: Option<PathBuf>,
}

impl TarEntry {
    fn new(name: String, data: Vec<u8>, source_url: String, local_path: Option<PathBuf>) -> Self {
        Self {
            name,
            data,
            source_url,
            local_path,
        }
    }

    /// Returns the archive member name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the raw entry bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the source shard URL.
    #[must_use]
    pub fn source_url(&self) -> &str {
        &self.source_url
    }

    /// Returns the local cache path when one is known.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }
}

/// Controls low-level tar stream reading.
///
/// The default matches Python `webdataset` by skipping shard metadata entries
/// such as `__metadata__/...`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TarReadOptions {
    skip_meta: bool,
}

impl TarReadOptions {
    /// Creates read options with default behavior.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables Python-style metadata entry skipping.
    #[must_use]
    pub fn skip_meta(mut self, skip_meta: bool) -> Self {
        self.skip_meta = skip_meta;
        self
    }

    /// Returns whether metadata entries are skipped.
    #[must_use]
    pub fn skips_meta(&self) -> bool {
        self.skip_meta
    }
}

impl Default for TarReadOptions {
    fn default() -> Self {
        Self { skip_meta: true }
    }
}

/// Splits an archive member path into a sample key and suffix.
///
/// The split follows Python `webdataset.tariterators.base_plus_ext`: the first
/// dot in the final path component separates the basename from all suffix
/// components.
///
/// # Errors
///
/// Returns an error when the parsed key or suffix violates naming invariants.
pub fn base_plus_ext(path: impl AsRef<str>) -> Result<Option<(SampleKey, Suffix)>> {
    let path = path.as_ref();
    let file_start = path.rfind('/').map_or(0, |index| index + 1);
    let filename = &path[file_start..];
    let Some(dot_offset) = filename.find('.') else {
        return Ok(None);
    };

    if dot_offset == 0 {
        return Ok(None);
    }

    let dot = file_start + dot_offset;
    let key = SampleKey::new(&path[..dot])?;
    let suffix = Suffix::new(&path[dot + 1..])?;

    Ok(Some((key, suffix)))
}

/// Reads raw samples from a local shard URL.
///
/// # Errors
///
/// Returns an error when the URL cannot be opened, the tar stream cannot be
/// read, or grouping detects duplicate suffixes.
pub fn read_samples(url: impl AsRef<str>) -> Result<Vec<Sample>> {
    read_samples_with_options(url, TarReadOptions::default())
}

/// Reads raw samples from a local shard URL with explicit read options.
///
/// # Errors
///
/// Returns an error when the URL cannot be opened, the tar stream cannot be
/// read, or grouping detects duplicate suffixes.
pub fn read_samples_with_options(
    url: impl AsRef<str>,
    options: TarReadOptions,
) -> Result<Vec<Sample>> {
    let url = url.as_ref();
    let reader = open_read(url)?;
    read_samples_from_reader_with_options(reader, url, options)
}

/// Reads raw samples from a tar stream.
///
/// Gzip-compressed tar streams are detected by magic bytes when the `gzip`
/// feature is enabled.
///
/// # Errors
///
/// Returns an error when the tar stream cannot be read or grouping detects
/// duplicate suffixes.
pub fn read_samples_from_reader(
    reader: impl Read,
    source_url: impl Into<String>,
) -> Result<Vec<Sample>> {
    read_samples_from_reader_with_options(reader, source_url, TarReadOptions::default())
}

/// Reads raw samples from a tar stream with explicit read options.
///
/// Gzip-compressed tar streams are detected by magic bytes when the `gzip`
/// feature is enabled.
///
/// # Errors
///
/// Returns an error when the tar stream cannot be read or grouping detects
/// duplicate suffixes.
pub fn read_samples_from_reader_with_options(
    reader: impl Read,
    source_url: impl Into<String>,
    options: TarReadOptions,
) -> Result<Vec<Sample>> {
    let source_url = source_url.into();
    let entries = read_entries_from_reader(reader, &source_url, None, options)?;
    group_entries(entries)
}

/// Reads raw samples from an opened URL stream.
///
/// The stream URL and local-path metadata are preserved on every returned
/// sample.
///
/// # Errors
///
/// Returns an error when the tar stream cannot be read or grouping detects
/// duplicate suffixes.
pub fn read_samples_from_opened_stream(stream: OpenedStream) -> Result<Vec<Sample>> {
    read_samples_from_opened_stream_with_options(stream, TarReadOptions::default())
}

/// Reads raw samples from an opened URL stream with explicit read options.
///
/// The stream URL and local-path metadata are preserved on every returned
/// sample.
///
/// # Errors
///
/// Returns an error when the tar stream cannot be read or grouping detects
/// duplicate suffixes.
pub fn read_samples_from_opened_stream_with_options(
    mut stream: OpenedStream,
    options: TarReadOptions,
) -> Result<Vec<Sample>> {
    let source_url = stream.url().to_owned();
    let local_path = stream.local_path().map(Path::to_path_buf);
    let entries =
        read_entries_from_reader(stream.reader(), &source_url, local_path.as_deref(), options)?;
    group_entries(entries)
}

fn read_entries_from_reader(
    reader: impl Read,
    source_url: &str,
    local_path: Option<&Path>,
    options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    let mut reader = BufReader::new(reader);
    let header = reader
        .fill_buf()
        .map_err(|source| Error::io("checking shard compression", source))?;

    if header.starts_with(&GZIP_MAGIC) {
        read_gzip_entries(reader, source_url, local_path, options)
    } else if header.starts_with(&BZIP2_MAGIC) {
        read_bzip2_entries(reader, source_url, local_path, options)
    } else if header.starts_with(&XZ_MAGIC) {
        read_xz_entries(reader, source_url, local_path, options)
    } else {
        read_tar_entries(reader, source_url, local_path, options)
    }
}

#[cfg(feature = "gzip")]
fn read_gzip_entries(
    reader: impl Read,
    source_url: &str,
    local_path: Option<&Path>,
    options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    read_tar_entries(GzDecoder::new(reader), source_url, local_path, options)
}

#[cfg(not(feature = "gzip"))]
fn read_gzip_entries(
    _reader: impl Read,
    source_url: &str,
    _local_path: Option<&Path>,
    _options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    Err(Error::unsupported_url(source_url, "gzip"))
}

#[cfg(feature = "bzip2")]
fn read_bzip2_entries(
    reader: impl Read,
    source_url: &str,
    local_path: Option<&Path>,
    options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    read_tar_entries(BzDecoder::new(reader), source_url, local_path, options)
}

#[cfg(not(feature = "bzip2"))]
fn read_bzip2_entries(
    _reader: impl Read,
    source_url: &str,
    _local_path: Option<&Path>,
    _options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    Err(Error::unsupported_url(source_url, "bzip2"))
}

#[cfg(feature = "xz")]
fn read_xz_entries(
    reader: impl Read,
    source_url: &str,
    local_path: Option<&Path>,
    options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    read_tar_entries(XzDecoder::new(reader), source_url, local_path, options)
}

#[cfg(not(feature = "xz"))]
fn read_xz_entries(
    _reader: impl Read,
    source_url: &str,
    _local_path: Option<&Path>,
    _options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    Err(Error::unsupported_url(source_url, "xz"))
}

fn read_tar_entries(
    reader: impl Read,
    source_url: &str,
    local_path: Option<&Path>,
    options: TarReadOptions,
) -> Result<Vec<TarEntry>> {
    let mut archive = ::tar::Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|source| Error::io("opening tar stream", source))?;
    let mut selected = Vec::new();

    for entry in entries {
        let mut entry = entry.map_err(|source| Error::io("reading tar entry", source))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }

        let name = entry
            .path()
            .map_err(|source| Error::io("reading tar entry path", source))?
            .to_string_lossy()
            .replace('\\', "/");

        if options.skip_meta && should_skip_metadata(&name) {
            continue;
        }

        let mut data =
            Vec::with_capacity(usize::try_from(entry.header().size().unwrap_or(0)).unwrap_or(0));
        entry
            .read_to_end(&mut data)
            .map_err(|source| Error::io("reading tar entry data", source))?;

        selected.push(TarEntry::new(
            name,
            data,
            source_url.to_owned(),
            local_path.map(Path::to_path_buf),
        ));
    }

    Ok(selected)
}

fn should_skip_metadata(name: &str) -> bool {
    if !name.contains('/') && name.starts_with("__") && name.ends_with("__") {
        return true;
    }

    if let Some(rest) = name.strip_prefix("__") {
        if let Some(end) = rest.find("__") {
            let after = &rest[end + 2..];
            return after.is_empty() || after.starts_with('/');
        }
    }

    false
}

fn group_entries(entries: impl IntoIterator<Item = TarEntry>) -> Result<Vec<Sample>> {
    let mut samples = Vec::new();
    let mut current: Option<Sample> = None;

    for entry in entries {
        let Some((key, suffix)) = base_plus_ext(&entry.name)? else {
            continue;
        };
        let suffix = Suffix::new(suffix.as_str().to_ascii_lowercase())?;

        if current
            .as_ref()
            .is_none_or(|sample| sample.key().as_str() != key.as_str())
        {
            if let Some(sample) = current.take() {
                if !sample.is_empty() {
                    samples.push(sample);
                }
            }

            current = Some(Sample::new(
                key,
                entry.source_url.clone(),
                entry.local_path.clone(),
            ));
        }

        let sample = current
            .as_mut()
            .expect("current sample is initialized before insertion");
        sample.insert(suffix, entry.data)?;
    }

    if let Some(sample) = current {
        if !sample.is_empty() {
            samples.push(sample);
        }
    }

    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::{base_plus_ext, should_skip_metadata};

    #[test]
    fn base_plus_ext_splits_all_suffixes() {
        let (key, suffix) = base_plus_ext("nested/sample.tar.gz")
            .expect("valid name")
            .expect("name has suffix");

        assert_eq!(key.as_str(), "nested/sample");
        assert_eq!(suffix.as_str(), "tar.gz");
    }

    #[test]
    fn base_plus_ext_ignores_names_without_suffixes() {
        assert!(base_plus_ext("sample").expect("valid name").is_none());
    }

    #[test]
    fn metadata_skip_matches_python_default() {
        assert!(should_skip_metadata("__key__"));
        assert!(should_skip_metadata("__metadata__/info.json"));
        assert!(!should_skip_metadata("sample.__key__.txt"));
    }
}
