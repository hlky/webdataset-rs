//! Shard URL types and shard-list implementations.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::{Error, Result, expand_urls};

/// A parsed shard location.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum UrlSpec {
    /// Read from standard input.
    Stdin,
    /// Write to standard output.
    Stdout,
    /// Read from a local path.
    File(PathBuf),
    /// Read from a remote URL.
    Url { scheme: String, url: String },
    /// Read from an explicitly unsafe command pipe.
    PipeCommand(String),
}

impl UrlSpec {
    /// Parses a URL string into a typed location.
    #[must_use]
    pub fn parse(url: impl AsRef<str>) -> Self {
        let url = url.as_ref();
        if url == "-" {
            return Self::Stdin;
        }

        if let Some(command) = url.strip_prefix("pipe:") {
            return Self::PipeCommand(command.to_owned());
        }

        if let Some(path) = strip_file_url(url) {
            return Self::File(PathBuf::from(path));
        }

        if let Some(scheme) = url_scheme(url) {
            return Self::Url {
                scheme: scheme.to_owned(),
                url: url.to_owned(),
            };
        }

        Self::File(PathBuf::from(url))
    }

    /// Parses a URL string for output.
    #[must_use]
    pub fn parse_output(url: impl AsRef<str>) -> Self {
        let url = url.as_ref();
        if url == "-" {
            Self::Stdout
        } else {
            Self::parse(url)
        }
    }
}

/// A shard selected for reading.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shard {
    url: String,
    local_path: Option<PathBuf>,
    metadata: ShardMetadata,
}

impl Shard {
    /// Creates a shard from a URL.
    #[must_use]
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            local_path: None,
            metadata: ShardMetadata::new(),
        }
    }

    /// Creates a shard with explicit local-path metadata.
    #[must_use]
    pub fn with_local_path(url: impl Into<String>, local_path: impl Into<PathBuf>) -> Self {
        Self {
            url: url.into(),
            local_path: Some(local_path.into()),
            metadata: ShardMetadata::new(),
        }
    }

    /// Creates a shard with source metadata.
    #[must_use]
    pub fn with_metadata(url: impl Into<String>, metadata: ShardMetadata) -> Self {
        Self {
            url: url.into(),
            local_path: None,
            metadata,
        }
    }

    /// Creates a shard with explicit local-path metadata and source metadata.
    #[must_use]
    pub fn with_local_path_and_metadata(
        url: impl Into<String>,
        local_path: impl Into<PathBuf>,
        metadata: ShardMetadata,
    ) -> Self {
        Self {
            url: url.into(),
            local_path: Some(local_path.into()),
            metadata,
        }
    }

    /// Returns the source URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the local cache path when one is known.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }

    /// Returns source metadata attached by a shard-list implementation.
    #[must_use]
    pub fn metadata(&self) -> &ShardMetadata {
        &self.metadata
    }

    /// Returns a source metadata value.
    #[must_use]
    pub fn metadata_value(&self, key: impl AsRef<str>) -> Option<&str> {
        self.metadata.get(key)
    }

    /// Inserts or replaces a source metadata value.
    pub fn set_metadata(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Option<String> {
        self.metadata.insert(key, value)
    }

    /// Adds source metadata and returns the updated shard.
    #[must_use]
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.set_metadata(key, value);
        self
    }
}

/// Metadata attached to a selected shard.
///
/// Shard metadata is intended for source-level information such as split names,
/// weights, or provenance from advanced shard-list implementations. It is not
/// serialized into tar entries by the raw reader.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ShardMetadata {
    values: BTreeMap<String, String>,
}

impl ShardMetadata {
    /// Creates empty shard metadata.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates metadata from key-value pairs.
    #[must_use]
    pub fn from_pairs<K, V>(pairs: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: Into<String>,
        V: Into<String>,
    {
        let mut metadata = Self::new();
        for (key, value) in pairs {
            metadata.insert(key, value);
        }
        metadata
    }

    /// Returns the number of metadata entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns whether no metadata entries are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns one metadata value.
    #[must_use]
    pub fn get(&self, key: impl AsRef<str>) -> Option<&str> {
        self.values.get(key.as_ref()).map(String::as_str)
    }

    /// Inserts or replaces one metadata value.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> Option<String> {
        self.values.insert(key.into(), value.into())
    }

    /// Iterates over metadata entries in deterministic key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.values
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }
}

/// An iterable list of shard URLs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimpleShardList {
    urls: Vec<String>,
}

/// An owning iterator over a [`SimpleShardList`].
#[derive(Debug)]
pub struct IntoIter {
    inner: std::vec::IntoIter<String>,
}

impl Iterator for IntoIter {
    type Item = Shard;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(Shard::new)
    }
}

impl SimpleShardList {
    /// Creates a shard list from already-expanded URLs.
    ///
    /// # Errors
    ///
    /// Returns an error if `urls` is empty.
    pub fn new(urls: impl IntoIterator<Item = impl Into<String>>) -> Result<Self> {
        Self::from_urls(urls)
    }

    /// Expands a URL pattern into a shard list.
    ///
    /// # Errors
    ///
    /// Returns an error when URL expansion fails.
    pub fn from_pattern(pattern: impl AsRef<str>) -> Result<Self> {
        Self::from_expanded(expand_urls(pattern)?)
    }

    /// Creates a shard list from already-expanded URLs.
    ///
    /// # Errors
    ///
    /// Returns an error if `urls` is empty.
    pub fn from_urls(urls: impl IntoIterator<Item = impl Into<String>>) -> Result<Self> {
        Self::from_expanded(urls.into_iter().map(Into::into).collect())
    }

    fn from_expanded(urls: Vec<String>) -> Result<Self> {
        if urls.is_empty() {
            return Err(Error::invalid_brace("", "shard list must not be empty"));
        }

        Ok(Self { urls })
    }

    /// Returns the number of shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.urls.len()
    }

    /// Returns whether this list has no shards.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.urls.is_empty()
    }

    /// Iterates over shards in order.
    pub fn iter(&self) -> impl Iterator<Item = Shard> + '_ {
        self.urls.iter().cloned().map(Shard::new)
    }
}

impl IntoIterator for SimpleShardList {
    type IntoIter = IntoIter;
    type Item = Shard;

    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            inner: self.urls.into_iter(),
        }
    }
}

/// A shard list that samples URLs with replacement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResampledShards {
    urls: Vec<String>,
    nshards: usize,
    seed: u64,
    deterministic: bool,
    epoch: u64,
}

/// Builds a [`ResampledShards`] value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResampledShardsBuilder {
    urls: Vec<String>,
    nshards: usize,
    seed: u64,
    deterministic: bool,
    empty_check: bool,
}

impl ResampledShards {
    /// Creates a builder from already-expanded URLs.
    #[must_use]
    pub fn builder(urls: impl IntoIterator<Item = impl Into<String>>) -> ResampledShardsBuilder {
        ResampledShardsBuilder {
            urls: urls.into_iter().map(Into::into).collect(),
            nshards: usize::MAX,
            seed: 0,
            deterministic: false,
            empty_check: true,
        }
    }

    /// Expands a URL pattern into a resampled shard list.
    ///
    /// # Errors
    ///
    /// Returns an error when URL expansion fails or the expanded list is empty.
    pub fn from_pattern(pattern: impl AsRef<str>) -> Result<Self> {
        Self::builder(expand_urls(pattern)?).build()
    }

    /// Returns the number of draws produced by each epoch.
    #[must_use]
    pub fn nshards(&self) -> usize {
        self.nshards
    }

    /// Returns the current epoch index.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns whether deterministic sampling is enabled.
    #[must_use]
    pub fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    /// Iterates over one epoch of sampled shards.
    pub fn iter_epoch(&mut self) -> ResampledShardsIter<'_> {
        let epoch = self.epoch;
        self.epoch = self.epoch.wrapping_add(1);
        let remaining = if self.urls.is_empty() {
            0
        } else {
            self.nshards
        };

        ResampledShardsIter {
            urls: &self.urls,
            remaining,
            rng: self.epoch_rng(epoch),
        }
    }

    fn epoch_rng(&self, epoch: u64) -> StdRng {
        if self.deterministic {
            StdRng::seed_from_u64(epoch_seed(self.seed, epoch))
        } else {
            StdRng::from_entropy()
        }
    }
}

impl ResampledShardsBuilder {
    /// Sets the number of shards sampled per epoch.
    #[must_use]
    pub fn nshards(mut self, nshards: usize) -> Self {
        self.nshards = nshards;
        self
    }

    /// Sets the base seed used for deterministic sampling.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enables or disables deterministic epoch sampling.
    #[must_use]
    pub fn deterministic(mut self, deterministic: bool) -> Self {
        self.deterministic = deterministic;
        self
    }

    /// Enables or disables rejecting empty shard lists.
    #[must_use]
    pub fn empty_check(mut self, empty_check: bool) -> Self {
        self.empty_check = empty_check;
        self
    }

    /// Builds the shard list.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if the list is empty and empty checking
    /// is enabled.
    pub fn build(self) -> Result<ResampledShards> {
        if self.empty_check && self.urls.is_empty() {
            return Err(Error::invalid_config(
                "resampled shard list must not be empty",
            ));
        }

        Ok(ResampledShards {
            urls: self.urls,
            nshards: self.nshards,
            seed: self.seed,
            deterministic: self.deterministic,
            epoch: 0,
        })
    }
}

/// An iterator over one resampled shard epoch.
#[derive(Debug)]
pub struct ResampledShardsIter<'a> {
    urls: &'a [String],
    remaining: usize,
    rng: StdRng,
}

impl Iterator for ResampledShardsIter<'_> {
    type Item = Shard;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || self.urls.is_empty() {
            return None;
        }

        self.remaining -= 1;
        let index = self.rng.gen_range(0..self.urls.len());
        Some(Shard::new(self.urls[index].clone()))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for ResampledShardsIter<'_> {}

/// How completed directory shard leases are recycled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DirectoryMode {
    /// Delete the active shard after it is processed.
    Unlink,
    /// Rename the active shard to a `._done_` marker after processing.
    Keep,
    /// Rename the active shard back to its original candidate path.
    Resample,
}

/// How a directory shard candidate is selected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DirectorySelect {
    /// Select a candidate randomly.
    Random,
    /// Select the candidate with the oldest modification time.
    Oldest,
}

/// A shard list backed by files in a directory.
#[derive(Debug)]
pub struct DirectoryShardList {
    path: PathBuf,
    matcher: DirectoryMatcher,
    mode: DirectoryMode,
    select: DirectorySelect,
    rng: StdRng,
}

/// Builds a [`DirectoryShardList`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DirectoryShardListBuilder {
    path: PathBuf,
    pattern: String,
    mode: DirectoryMode,
    select: DirectorySelect,
    seed: Option<u64>,
}

impl DirectoryShardList {
    /// Creates a builder for a directory shard queue.
    #[must_use]
    pub fn builder(path: impl Into<PathBuf>) -> DirectoryShardListBuilder {
        DirectoryShardListBuilder {
            path: path.into(),
            pattern: "*.{tar,tgz,tar.tgz}".to_owned(),
            mode: DirectoryMode::Resample,
            select: DirectorySelect::Random,
            seed: None,
        }
    }

    /// Returns the directory being scanned.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the configured lease recycling mode.
    #[must_use]
    pub fn mode(&self) -> DirectoryMode {
        self.mode
    }

    /// Returns the configured candidate selection mode.
    #[must_use]
    pub fn select(&self) -> DirectorySelect {
        self.select
    }

    /// Selects and activates one shard from the directory.
    ///
    /// The selected file is renamed to an active path ending in the current
    /// process id. Finish the returned [`ShardLease`] to recycle that file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if scanning or renaming the directory entry fails.
    pub fn next_shard(&mut self) -> Result<Option<ShardLease>> {
        let candidates = self.scan_candidates()?;
        if candidates.is_empty() {
            return Ok(None);
        }

        let candidate = self.select_candidate(candidates);
        let active_path = active_path(&candidate.path)?;
        fs::rename(&candidate.path, &active_path)
            .map_err(|source| Error::io("activating directory shard", source))?;

        let url = active_path.to_string_lossy().into_owned();
        Ok(Some(ShardLease {
            url,
            active_path,
            original_path: candidate.path,
            mode: self.mode,
            finished: false,
        }))
    }

    fn scan_candidates(&self) -> Result<Vec<DirectoryCandidate>> {
        let mut candidates = Vec::new();
        for entry in fs::read_dir(&self.path)
            .map_err(|source| Error::io("reading shard directory", source))?
        {
            let entry =
                entry.map_err(|source| Error::io("reading directory shard entry", source))?;
            let file_type = entry
                .file_type()
                .map_err(|source| Error::io("reading directory shard file type", source))?;
            if !file_type.is_file() {
                continue;
            }

            let path = entry.path();
            if !self.matcher.matches(&path) {
                continue;
            }

            let modified = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .map_err(|source| Error::io("reading directory shard metadata", source))?;
            candidates.push(DirectoryCandidate { path, modified });
        }
        Ok(candidates)
    }

    fn select_candidate(&mut self, mut candidates: Vec<DirectoryCandidate>) -> DirectoryCandidate {
        match self.select {
            DirectorySelect::Random => {
                let index = self.rng.gen_range(0..candidates.len());
                candidates.swap_remove(index)
            }
            DirectorySelect::Oldest => {
                candidates.sort_by(|left, right| {
                    left.modified
                        .cmp(&right.modified)
                        .then_with(|| left.path.cmp(&right.path))
                });
                candidates.swap_remove(0)
            }
        }
    }
}

impl DirectoryShardListBuilder {
    /// Sets the file pattern for candidate shards.
    ///
    /// Supported patterns are `*.ext` and `*.{ext,other.ext}`.
    #[must_use]
    pub fn pattern(mut self, pattern: impl Into<String>) -> Self {
        self.pattern = pattern.into();
        self
    }

    /// Sets how active shards are recycled after processing.
    #[must_use]
    pub fn mode(mut self, mode: DirectoryMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets how candidate shards are selected.
    #[must_use]
    pub fn select(mut self, select: DirectorySelect) -> Self {
        self.select = select;
        self
    }

    /// Sets a deterministic seed for random candidate selection.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Builds the directory shard list.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if the pattern is unsupported.
    pub fn build(self) -> Result<DirectoryShardList> {
        let matcher = DirectoryMatcher::parse(&self.pattern)?;
        let rng = self
            .seed
            .map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);

        Ok(DirectoryShardList {
            path: self.path,
            matcher,
            mode: self.mode,
            select: self.select,
            rng,
        })
    }
}

impl Iterator for DirectoryShardList {
    type Item = Result<ShardLease>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_shard() {
            Ok(Some(lease)) => Some(Ok(lease)),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        }
    }
}

/// An active directory shard that is recycled when finished.
#[derive(Debug)]
pub struct ShardLease {
    url: String,
    active_path: PathBuf,
    original_path: PathBuf,
    mode: DirectoryMode,
    finished: bool,
}

impl ShardLease {
    /// Returns the active shard URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the active shard path.
    #[must_use]
    pub fn active_path(&self) -> &Path {
        &self.active_path
    }

    /// Returns the candidate path before activation.
    #[must_use]
    pub fn original_path(&self) -> &Path {
        &self.original_path
    }

    /// Returns the recycling mode for this lease.
    #[must_use]
    pub fn mode(&self) -> DirectoryMode {
        self.mode
    }

    /// Returns this lease as a [`Shard`].
    #[must_use]
    pub fn shard(&self) -> Shard {
        Shard::with_local_path(self.url.clone(), self.active_path.clone())
    }

    /// Recycles the active shard.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if deleting or renaming the active file fails.
    pub fn finish(mut self) -> Result<()> {
        self.recycle()
    }

    fn recycle(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }

        match self.mode {
            DirectoryMode::Unlink => fs::remove_file(&self.active_path)
                .map_err(|source| Error::io("removing active directory shard", source))?,
            DirectoryMode::Keep => {
                let done = done_path(&self.active_path)?;
                ensure_target_absent(&done)?;
                fs::rename(&self.active_path, &done)
                    .map_err(|source| Error::io("keeping active directory shard", source))?;
            }
            DirectoryMode::Resample => {
                let resampled = without_last_extension(&self.active_path)?;
                ensure_target_absent(&resampled)?;
                fs::rename(&self.active_path, &resampled)
                    .map_err(|source| Error::io("resampling active directory shard", source))?;
            }
        }

        self.finished = true;
        Ok(())
    }
}

impl Drop for ShardLease {
    fn drop(&mut self) {
        let _ = self.recycle();
    }
}

/// Opens a shard URL for reading.
///
/// # Errors
///
/// Returns [`Error::Io`] for local file failures and [`Error::UnsupportedUrl`]
/// for remote URLs or pipe commands that are not enabled.
pub fn open_read(url: impl AsRef<str>) -> Result<Box<dyn Read>> {
    let url = url.as_ref();
    match UrlSpec::parse(url) {
        UrlSpec::Stdin => Ok(Box::new(io::stdin())),
        UrlSpec::Stdout => Err(Error::unsupported_url(url, "stdout")),
        UrlSpec::File(path) => File::open(&path)
            .map(|file| Box::new(file) as Box<dyn Read>)
            .map_err(|source| Error::io("opening local shard", source)),
        UrlSpec::Url { scheme, .. } => Err(Error::unsupported_url(url, scheme)),
        UrlSpec::PipeCommand(_) => Err(Error::unsupported_url(url, "pipe")),
    }
}

/// Opens a shard URL for writing.
///
/// The output URL `-` writes to standard output. Remote URLs and command pipes
/// are intentionally not opened for writing by the core crate.
///
/// # Errors
///
/// Returns [`Error::Io`] for local file failures and [`Error::UnsupportedUrl`]
/// for read-only or remote URL kinds.
pub fn open_write(url: impl AsRef<str>) -> Result<Box<dyn Write>> {
    let url = url.as_ref();
    match UrlSpec::parse_output(url) {
        UrlSpec::Stdout => Ok(Box::new(io::stdout())),
        UrlSpec::Stdin => Err(Error::unsupported_url(url, "stdin")),
        UrlSpec::File(path) => File::create(&path)
            .map(|file| Box::new(file) as Box<dyn Write>)
            .map_err(|source| Error::io("creating local shard", source)),
        UrlSpec::Url { scheme, .. } => Err(Error::unsupported_url(url, scheme)),
        UrlSpec::PipeCommand(_) => Err(Error::unsupported_url(url, "pipe")),
    }
}

fn strip_file_url(url: &str) -> Option<String> {
    let path = url
        .strip_prefix("file://")
        .or_else(|| url.strip_prefix("file:"))?;

    #[cfg(windows)]
    {
        let bytes = path.as_bytes();
        if bytes.len() >= 4
            && bytes[0] == b'/'
            && bytes[2] == b':'
            && (bytes[3] == b'/' || bytes[3] == b'\\')
        {
            return Some(path[1..].to_owned());
        }
    }

    Some(path.to_owned())
}

fn url_scheme(url: &str) -> Option<&str> {
    let colon = url.find(':')?;
    let first_separator = url.find(['/', '\\']).unwrap_or(usize::MAX);
    let scheme = &url[..colon];

    (colon < first_separator
        && scheme.len() > 1
        && scheme
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.')))
    .then_some(scheme)
}

fn epoch_seed(seed: u64, epoch: u64) -> u64 {
    let mut mixed = seed ^ 0x9E37_79B9_7F4A_7C15;
    mixed ^= epoch.wrapping_add(0xBF58_476D_1CE4_E5B9);
    mixed = mixed.wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DirectoryMatcher {
    suffixes: Vec<String>,
}

impl DirectoryMatcher {
    fn parse(pattern: &str) -> Result<Self> {
        let Some(rest) = pattern.strip_prefix("*.") else {
            return Err(Error::invalid_config(
                "directory shard patterns must be `*.ext` or `*.{ext,other.ext}`",
            ));
        };

        let parts: Vec<&str> = if let Some(body) = rest
            .strip_prefix('{')
            .and_then(|body| body.strip_suffix('}'))
        {
            body.split(',').collect()
        } else {
            vec![rest]
        };

        let mut suffixes = Vec::with_capacity(parts.len());
        for part in parts {
            let suffix = part.trim().trim_start_matches('.');
            if suffix.is_empty() {
                return Err(Error::invalid_config(
                    "directory shard pattern suffix must not be empty",
                ));
            }
            suffixes.push(suffix.to_owned());
        }

        suffixes.sort();
        suffixes.dedup();
        Ok(Self { suffixes })
    }

    fn matches(&self, path: &Path) -> bool {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                self.suffixes
                    .iter()
                    .any(|suffix| name.ends_with(&format!(".{suffix}")))
            })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DirectoryCandidate {
    path: PathBuf,
    modified: SystemTime,
}

fn active_path(candidate: &Path) -> Result<PathBuf> {
    let file_name = candidate
        .file_name()
        .ok_or_else(|| Error::invalid_config("directory shard candidate has no file name"))?;
    let mut active_name = file_name.to_os_string();
    active_name.push(format!("._{}_", std::process::id()));
    Ok(candidate.with_file_name(active_name))
}

fn without_last_extension(path: &Path) -> Result<PathBuf> {
    let stem = path
        .file_stem()
        .ok_or_else(|| Error::invalid_config("directory shard path has no removable extension"))?;
    Ok(path_with_file_name(path, stem.to_os_string()))
}

fn done_path(active: &Path) -> Result<PathBuf> {
    let base = without_last_extension(active)?;
    let file_name = base
        .file_name()
        .ok_or_else(|| Error::invalid_config("directory shard path has no file name"))?;
    let mut done_name = file_name.to_os_string();
    done_name.push("._done_");
    Ok(base.with_file_name(done_name))
}

fn path_with_file_name(path: &Path, file_name: OsString) -> PathBuf {
    let mut next = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    next.push(file_name);
    next
}

fn ensure_target_absent(path: &Path) -> Result<()> {
    if path
        .try_exists()
        .map_err(|source| Error::io("checking directory shard target", source))?
    {
        return Err(Error::invalid_config(format!(
            "directory shard target already exists: {}",
            path.display()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SimpleShardList, UrlSpec};

    #[test]
    fn shard_list_expands_patterns() {
        let shards = SimpleShardList::from_pattern("test-{000000..000002}.tar")
            .expect("valid shard pattern");
        let urls = shards
            .iter()
            .map(|shard| shard.url().to_owned())
            .collect::<Vec<_>>();

        assert_eq!(
            urls,
            ["test-000000.tar", "test-000001.tar", "test-000002.tar"]
        );
    }

    #[test]
    fn windows_drive_paths_are_local_files() {
        let parsed = UrlSpec::parse("C:\\data\\sample.tgz");

        assert!(matches!(parsed, UrlSpec::File(_)));
    }

    #[test]
    fn dash_is_contextual_stdio() {
        assert!(matches!(UrlSpec::parse("-"), UrlSpec::Stdin));
        assert!(matches!(UrlSpec::parse_output("-"), UrlSpec::Stdout));
    }
}
