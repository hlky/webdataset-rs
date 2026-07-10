//! Streaming openers and local file caches.

use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
#[cfg(feature = "pipe-command")]
use std::process::{Child, ChildStdout as ProcessChildStdout, Command, Stdio};
use std::time::{Duration, SystemTime};

use crate::shard::UrlSpec;
use crate::{Error, Result};

const TAR_MAGIC_OFFSET: usize = 257;
const TAR_MAGIC: &[u8] = b"ustar";
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const BZIP2_MAGIC: [u8; 3] = *b"BZh";
const XZ_MAGIC: [u8; 6] = [0xfd, b'7', b'z', b'X', b'Z', 0x00];
const DEFAULT_CACHE_SIZE: u64 = 1_000_000_000_000;
const REWRITE_ENV: &str = "GOPEN_REWRITE";

/// A literal URL prefix rewrite rule.
///
/// The rule replaces `prefix` with `replacement` when a URL starts with that
/// prefix. URL rewrites are applied only when [`SecurityOptions`] allows them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UrlRewrite {
    prefix: String,
    replacement: String,
}

impl UrlRewrite {
    /// Creates a literal prefix rewrite rule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when `prefix` is empty.
    pub fn new(prefix: impl Into<String>, replacement: impl Into<String>) -> Result<Self> {
        let prefix = prefix.into();
        if prefix.is_empty() {
            return Err(Error::invalid_config(
                "URL rewrite prefix must not be empty",
            ));
        }

        Ok(Self {
            prefix,
            replacement: replacement.into(),
        })
    }

    /// Returns the URL prefix matched by this rule.
    #[must_use]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Returns the replacement inserted for this rule's prefix.
    #[must_use]
    pub fn replacement(&self) -> &str {
        &self.replacement
    }

    fn apply(&self, url: &str) -> Option<String> {
        url.strip_prefix(&self.prefix)
            .map(|rest| format!("{}{}", self.replacement, rest))
    }
}

/// Security controls for URL opening.
///
/// The default permits local file reads and safe network reads, while leaving
/// shell-command pipes and environment URL rewrites unavailable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SecurityOptions {
    /// Allows opening local paths and `file:` URLs.
    pub allow_local_files: bool,
    /// Allows command-backed `pipe:` URLs.
    pub allow_pipe_commands: bool,
    /// Allows environment-driven URL rewrites.
    pub allow_url_rewrites: bool,
}

impl SecurityOptions {
    /// Returns a strict configuration that blocks local files and unsafe URLs.
    #[must_use]
    pub fn strict() -> Self {
        Self {
            allow_local_files: false,
            allow_pipe_commands: false,
            allow_url_rewrites: false,
        }
    }
}

impl Default for SecurityOptions {
    fn default() -> Self {
        Self {
            allow_local_files: true,
            allow_pipe_commands: false,
            allow_url_rewrites: false,
        }
    }
}

/// A stream opened from a URL.
pub struct OpenedStream {
    url: String,
    local_path: Option<PathBuf>,
    reader: Box<dyn Read>,
}

impl OpenedStream {
    fn new(url: impl Into<String>, local_path: Option<PathBuf>, reader: Box<dyn Read>) -> Self {
        Self {
            url: url.into(),
            local_path,
            reader,
        }
    }

    /// Returns the source URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the local path when this stream came from local storage.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }

    /// Borrows the underlying reader.
    pub fn reader(&mut self) -> &mut dyn Read {
        self.reader.as_mut()
    }

    /// Consumes this value and returns the underlying reader.
    #[must_use]
    pub fn into_reader(self) -> Box<dyn Read> {
        self.reader
    }
}

impl fmt::Debug for OpenedStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenedStream")
            .field("url", &self.url)
            .field("local_path", &self.local_path)
            .finish_non_exhaustive()
    }
}

/// Opens local and remote URLs as byte streams.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamingOpen {
    security: SecurityOptions,
    rewrite_rules: Vec<UrlRewrite>,
}

impl StreamingOpen {
    /// Creates a streaming opener with default security options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a streaming opener with explicit security options.
    #[must_use]
    pub fn with_security(security: SecurityOptions) -> Self {
        Self {
            security,
            rewrite_rules: Vec::new(),
        }
    }

    /// Adds literal prefix URL rewrite rules.
    #[must_use]
    pub fn with_rewrite_rules(mut self, rules: impl IntoIterator<Item = UrlRewrite>) -> Self {
        self.rewrite_rules.extend(rules);
        self
    }

    /// Returns the configured URL rewrite rules.
    #[must_use]
    pub fn rewrite_rules(&self) -> &[UrlRewrite] {
        &self.rewrite_rules
    }

    /// Applies configured URL rewrite rules to one URL.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when rewrite rules are configured or
    /// present in `GOPEN_REWRITE` but URL rewrites are not allowed.
    pub fn rewrite_url(&self, url: impl AsRef<str>) -> Result<String> {
        let env_rules = std::env::var(REWRITE_ENV).ok();
        rewrite_url_with_rules(
            url.as_ref(),
            self.security.allow_url_rewrites,
            &self.rewrite_rules,
            env_rules.as_deref(),
        )
    }

    /// Opens one URL.
    ///
    /// # Errors
    ///
    /// Returns an error when the URL is blocked, unsupported, or cannot be
    /// opened.
    pub fn open(&self, url: impl AsRef<str>) -> Result<OpenedStream> {
        let url = self.rewrite_url(url.as_ref())?;
        self.open_rewritten(&url)
    }

    fn open_rewritten(&self, url: &str) -> Result<OpenedStream> {
        match UrlSpec::parse(url) {
            UrlSpec::Stdin => Ok(OpenedStream::new(url, None, Box::new(io::stdin()))),
            UrlSpec::Stdout => Err(Error::unsupported_url(url, "stdout")),
            UrlSpec::File(path) => {
                if !self.security.allow_local_files {
                    return Err(Error::unsupported_url(url, "file"));
                }
                let reader = File::open(&path)
                    .map_err(|source| Error::io("opening local stream", source))?;
                Ok(OpenedStream::new(url, Some(path), Box::new(reader)))
            }
            UrlSpec::Url { scheme, url } if scheme == "http" || scheme == "https" => {
                open_http_stream(&url)
            }
            UrlSpec::Url { scheme, url } => Err(Error::unsupported_url(url, scheme)),
            UrlSpec::PipeCommand(command) => {
                if !self.security.allow_pipe_commands {
                    return Err(Error::unsupported_url(url, "pipe"));
                }
                open_pipe_stream(url, &command)
            }
        }
    }

    /// Opens an iterator of URLs.
    pub fn open_iter<'a, I>(&'a self, urls: I) -> impl Iterator<Item = Result<OpenedStream>> + 'a
    where
        I: IntoIterator,
        I::Item: Into<String>,
        I::IntoIter: 'a,
    {
        urls.into_iter().map(|url| self.open(url.into()))
    }
}

/// Returns whether a URL refers to local storage.
#[must_use]
pub fn is_local_url(url: impl AsRef<str>) -> bool {
    matches!(
        UrlSpec::parse(url.as_ref()),
        UrlSpec::File(_) | UrlSpec::Stdin
    )
}

/// Rewrites one URL using explicit rules and `GOPEN_REWRITE`.
///
/// Explicit rules are applied first. `GOPEN_REWRITE` uses the Python-compatible
/// `prefix=replacement;...` format, with literal prefix matching.
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] when URL rewriting is disabled but rules
/// are present, or when a rewrite rule is malformed.
pub fn rewrite_url(url: impl AsRef<str>, security: &SecurityOptions) -> Result<String> {
    let env_rules = std::env::var(REWRITE_ENV).ok();
    rewrite_url_with_rules(
        url.as_ref(),
        security.allow_url_rewrites,
        &[],
        env_rules.as_deref(),
    )
}

/// Converts a URL into the default cache-file name.
///
/// Common file, HTTP, FTP, and cloud schemes use the last path component plus
/// `ndir` parent components. Unknown schemes are percent-encoded and truncated
/// to the last 128 bytes, matching Python `webdataset` behavior for common
/// cache names.
#[must_use]
pub fn url_to_cache_name(url: impl AsRef<str>, ndir: usize) -> String {
    let url = url.as_ref();
    let (scheme, path) = split_url_scheme_path(url);

    if matches!(
        scheme,
        "" | "file" | "http" | "https" | "ftp" | "ftps" | "gs" | "s3" | "ais"
    ) {
        let path = path.trim_start_matches('/');
        let parts = path.split('/').collect::<Vec<_>>();
        let keep = ndir.saturating_add(1).min(parts.len());
        return parts[parts.len() - keep..].join("/");
    }

    percent_encode_unknown_url(url)
}

/// Checks whether a path looks like a tar or gzip-compressed tar archive.
///
/// # Errors
///
/// Returns [`Error::Io`] when the file cannot be opened or read.
pub fn check_tar_format(path: impl AsRef<Path>) -> Result<bool> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|source| Error::io("opening cache file", source))?;
    let mut header = [0u8; 512];
    let read = file
        .read(&mut header)
        .map_err(|source| Error::io("reading cache file header", source))?;

    if read >= 2 && header[..2] == GZIP_MAGIC {
        return Ok(true);
    }

    if read >= BZIP2_MAGIC.len() && header[..BZIP2_MAGIC.len()] == BZIP2_MAGIC {
        return Ok(true);
    }

    if read >= XZ_MAGIC.len() && header[..XZ_MAGIC.len()] == XZ_MAGIC {
        return Ok(true);
    }

    Ok(read >= TAR_MAGIC_OFFSET + TAR_MAGIC.len()
        && &header[TAR_MAGIC_OFFSET..TAR_MAGIC_OFFSET + TAR_MAGIC.len()] == TAR_MAGIC)
}

/// Removes least-recently-used cache files when a cache exceeds its size cap.
#[derive(Clone, Debug)]
pub struct LruCleanup {
    cache_dir: PathBuf,
    cache_size: u64,
    interval: Option<Duration>,
    last_run: Option<SystemTime>,
}

impl LruCleanup {
    /// Creates an LRU cleaner for a cache directory.
    #[must_use]
    pub fn new(cache_dir: impl AsRef<Path>, cache_size: u64) -> Self {
        Self {
            cache_dir: cache_dir.as_ref().to_path_buf(),
            cache_size,
            interval: Some(Duration::from_secs(30)),
            last_run: None,
        }
    }

    /// Sets the minimum cleanup interval.
    #[must_use]
    pub fn interval(mut self, interval: Option<Duration>) -> Self {
        self.interval = interval;
        self
    }

    /// Returns the configured cache directory.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Runs cleanup using the system clock and filesystem metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if cache metadata cannot be read or deletion fails.
    pub fn cleanup(&mut self) -> Result<()> {
        self.cleanup_by(SystemTime::now(), file_lru_key)
    }

    /// Runs cleanup with an injected clock and key function.
    ///
    /// # Errors
    ///
    /// Returns an error if cache metadata cannot be read or deletion fails.
    pub fn cleanup_by(
        &mut self,
        now: SystemTime,
        key: impl Fn(&Path) -> Result<SystemTime>,
    ) -> Result<()> {
        if !self.cache_dir.exists() {
            self.last_run = Some(now);
            return Ok(());
        }

        if let (Some(interval), Some(last_run)) = (self.interval, self.last_run) {
            if now
                .duration_since(last_run)
                .is_ok_and(|elapsed| elapsed < interval)
            {
                return Ok(());
            }
        }

        let mut files = Vec::new();
        collect_files(&self.cache_dir, &mut files)?;

        let mut total = 0u64;
        let mut keyed_files = Vec::with_capacity(files.len());
        for path in files {
            let metadata = match fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(source) => return Err(Error::io("reading cache metadata", source)),
            };
            total = total.saturating_add(metadata.len());
            keyed_files.push((key(&path)?, path, metadata.len()));
        }

        if total <= self.cache_size {
            self.last_run = Some(now);
            return Ok(());
        }

        keyed_files.sort_by_key(|(key, _, _)| *key);
        for (_, path, size) in keyed_files {
            if total <= self.cache_size {
                break;
            }
            match fs::remove_file(&path) {
                Ok(()) => total = total.saturating_sub(size),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(source) => return Err(Error::io("removing cache file", source)),
            }
        }

        self.last_run = Some(now);
        Ok(())
    }
}

/// Builds a [`FileCache`].
#[derive(Clone, Debug)]
pub struct FileCacheBuilder {
    cache_dir: PathBuf,
    cache_size: Option<u64>,
    cleanup_interval: Option<Duration>,
    validate_tar: bool,
    streaming_open: StreamingOpen,
}

impl FileCacheBuilder {
    /// Creates a builder for `cache_dir`.
    #[must_use]
    pub fn new(cache_dir: impl AsRef<Path>) -> Self {
        Self {
            cache_dir: cache_dir.as_ref().to_path_buf(),
            cache_size: Some(DEFAULT_CACHE_SIZE),
            cleanup_interval: Some(Duration::from_secs(30)),
            validate_tar: true,
            streaming_open: StreamingOpen::new(),
        }
    }

    /// Sets the maximum cache size. Use `None` to disable cleanup.
    #[must_use]
    pub fn cache_size(mut self, cache_size: Option<u64>) -> Self {
        self.cache_size = cache_size;
        self
    }

    /// Sets the cleanup interval.
    #[must_use]
    pub fn cleanup_interval(mut self, interval: Option<Duration>) -> Self {
        self.cleanup_interval = interval;
        self
    }

    /// Enables or disables tar/gzip validation after downloads.
    #[must_use]
    pub fn validate_tar(mut self, validate_tar: bool) -> Self {
        self.validate_tar = validate_tar;
        self
    }

    /// Uses an explicit streaming opener.
    #[must_use]
    pub fn streaming_open(mut self, streaming_open: StreamingOpen) -> Self {
        self.streaming_open = streaming_open;
        self
    }

    /// Builds the cache.
    #[must_use]
    pub fn build(self) -> FileCache {
        let cleaner = self.cache_size.map(|cache_size| {
            LruCleanup::new(&self.cache_dir, cache_size).interval(self.cleanup_interval)
        });

        FileCache {
            cache_dir: self.cache_dir,
            cleaner,
            validate_tar: self.validate_tar,
            streaming_open: self.streaming_open,
        }
    }
}

/// Caches remote shards as local files.
#[derive(Debug)]
pub struct FileCache {
    cache_dir: PathBuf,
    cleaner: Option<LruCleanup>,
    validate_tar: bool,
    streaming_open: StreamingOpen,
}

impl FileCache {
    /// Creates a cache builder.
    #[must_use]
    pub fn builder(cache_dir: impl AsRef<Path>) -> FileCacheBuilder {
        FileCacheBuilder::new(cache_dir)
    }

    /// Creates a cache with default settings.
    #[must_use]
    pub fn new(cache_dir: impl AsRef<Path>) -> Self {
        Self::builder(cache_dir).build()
    }

    /// Returns the cache directory.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Returns the local file path for `url`, downloading it if needed.
    ///
    /// # Errors
    ///
    /// Returns an error when opening, downloading, validating, or writing
    /// fails.
    pub fn get_file(&mut self, url: impl AsRef<str>) -> Result<PathBuf> {
        let url = self.streaming_open.rewrite_url(url.as_ref())?;
        self.get_file_rewritten(&url)
    }

    fn get_file_rewritten(&mut self, url: &str) -> Result<PathBuf> {
        if let Some(path) = local_path(url) {
            return Ok(path);
        }

        let cache_name = url_to_cache_name(url, 0);
        if cache_name.is_empty() {
            return Err(Error::invalid_config(
                "URL does not contain a cache file name",
            ));
        }

        let dest = self.cache_dir.join(cache_name);
        if dest.exists() {
            return Ok(dest);
        }

        if let Some(cleaner) = &mut self.cleaner {
            cleaner.cleanup()?;
        }

        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|source| Error::io("creating cache directory", source))?;
        }

        self.download_atomic(url, &dest)?;
        if self.validate_tar && !check_tar_format(&dest)? {
            let preview = preview_bytes(&dest)?;
            let _ = fs::remove_file(&dest);
            return Err(Error::validation(
                dest.display().to_string(),
                format!("not a tar or gzip archive; first bytes: {preview:?}"),
            ));
        }

        Ok(dest)
    }

    /// Opens a URL through the cache.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be cached or opened.
    pub fn open(&mut self, url: impl AsRef<str>) -> Result<OpenedStream> {
        let url = self.streaming_open.rewrite_url(url.as_ref())?;
        let path = self.get_file_rewritten(&url)?;
        let reader =
            File::open(&path).map_err(|source| Error::io("opening cached file", source))?;
        Ok(OpenedStream::new(url, Some(path), Box::new(reader)))
    }

    fn download_atomic(&self, url: &str, dest: &Path) -> Result<()> {
        let temp = temp_download_path(dest);
        let mut opened = self.streaming_open.open_rewritten(url)?;
        let mut file =
            File::create(&temp).map_err(|source| Error::io("creating temp cache file", source))?;
        io::copy(opened.reader(), &mut file)
            .map_err(|source| Error::io("downloading cache file", source))?;
        drop(file);
        fs::rename(&temp, dest).map_err(|source| Error::io("renaming temp cache file", source))
    }
}

fn local_path(url: &str) -> Option<PathBuf> {
    match UrlSpec::parse(url) {
        UrlSpec::File(path) => Some(path),
        UrlSpec::Stdin | UrlSpec::Stdout | UrlSpec::Url { .. } | UrlSpec::PipeCommand(_) => None,
    }
}

fn rewrite_url_with_rules(
    url: &str,
    allow_url_rewrites: bool,
    explicit_rules: &[UrlRewrite],
    environment_rules: Option<&str>,
) -> Result<String> {
    if explicit_rules.is_empty() && environment_rules.is_none() {
        return Ok(url.to_owned());
    }

    if !allow_url_rewrites {
        return Err(Error::invalid_config(
            "URL rewriting requires `allow_url_rewrites`",
        ));
    }

    for rule in explicit_rules {
        if let Some(rewritten) = rule.apply(url) {
            return Ok(rewritten);
        }
    }

    if let Some(environment_rules) = environment_rules {
        for rule in parse_rewrite_rules(environment_rules)? {
            if let Some(rewritten) = rule.apply(url) {
                return Ok(rewritten);
            }
        }
    }

    Ok(url.to_owned())
}

fn parse_rewrite_rules(rules: &str) -> Result<Vec<UrlRewrite>> {
    let mut parsed = Vec::new();
    for raw_rule in rules.split(';') {
        if raw_rule.is_empty() {
            continue;
        }
        let Some((prefix, replacement)) = raw_rule.split_once('=') else {
            return Err(Error::invalid_config(
                "URL rewrite rules must use `prefix=replacement`",
            ));
        };
        parsed.push(UrlRewrite::new(prefix, replacement)?);
    }
    Ok(parsed)
}

fn split_url_scheme_path(url: &str) -> (&str, &str) {
    let Some(colon) = url.find(':') else {
        return ("", url);
    };

    let scheme = &url[..colon];
    if !scheme
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'))
    {
        return ("", url);
    }

    let rest = &url[colon + 1..];
    if scheme == "file" {
        return (scheme, rest.trim_start_matches('/'));
    }

    if let Some(after_authority) = rest.strip_prefix("//") {
        let path = after_authority
            .find('/')
            .map_or("", |index| &after_authority[index..]);
        (scheme, path)
    } else {
        (scheme, rest)
    }
}

fn percent_encode_unknown_url(url: &str) -> String {
    let mut encoded = String::with_capacity(url.len());
    for byte in url.bytes() {
        if byte.is_ascii_alphanumeric() || b"_.-~+{}*,".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            write!(&mut encoded, "%{byte:02X}").expect("writing to a String should not fail");
        }
    }

    if encoded.len() > 128 {
        encoded[encoded.len() - 128..].to_owned()
    } else {
        encoded
    }
}

fn collect_files(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).map_err(|source| Error::io("reading cache directory", source))? {
        let entry = entry.map_err(|source| Error::io("reading cache directory entry", source))?;
        let path = entry.path();
        let metadata = entry
            .metadata()
            .map_err(|source| Error::io("reading cache entry metadata", source))?;
        if metadata.is_dir() {
            collect_files(&path, files)?;
        } else if metadata.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

fn file_lru_key(path: &Path) -> Result<SystemTime> {
    let metadata =
        fs::metadata(path).map_err(|source| Error::io("reading cache metadata", source))?;
    metadata
        .accessed()
        .or_else(|_| metadata.modified())
        .map_err(|source| Error::io("reading cache timestamp", source))
}

fn temp_download_path(dest: &Path) -> PathBuf {
    let filename = dest
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("download");
    dest.with_file_name(format!("{filename}.temp{}", std::process::id()))
}

fn preview_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut file =
        File::open(path).map_err(|source| Error::io("opening invalid cache file", source))?;
    let mut data = vec![0u8; 64];
    let read = file
        .read(&mut data)
        .map_err(|source| Error::io("reading invalid cache file", source))?;
    data.truncate(read);
    Ok(data)
}

#[cfg(feature = "http")]
fn open_http_stream(url: &str) -> Result<OpenedStream> {
    let response = ureq::get(url)
        .call()
        .map_err(|source| Error::http(url, source.to_string()))?;
    Ok(OpenedStream::new(
        url,
        None,
        Box::new(response.into_reader()),
    ))
}

#[cfg(not(feature = "http"))]
fn open_http_stream(url: &str) -> Result<OpenedStream> {
    Err(Error::unsupported_url(url, "http"))
}

#[cfg(feature = "pipe-command")]
fn open_pipe_stream(url: &str, command: &str) -> Result<OpenedStream> {
    if command.trim().is_empty() {
        return Err(Error::invalid_config("pipe command must not be empty"));
    }

    let mut child = shell_command(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|source| Error::io("starting pipe command", source))?;
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(Error::io(
            "opening pipe command stdout",
            io::Error::other("child process did not expose stdout"),
        ));
    };

    Ok(OpenedStream::new(
        url,
        None,
        Box::new(CommandPipeReader {
            command: command.to_owned(),
            child,
            stdout,
            status_checked: false,
        }),
    ))
}

#[cfg(not(feature = "pipe-command"))]
fn open_pipe_stream(url: &str, _command: &str) -> Result<OpenedStream> {
    Err(Error::unsupported_url(url, "pipe"))
}

#[cfg(feature = "pipe-command")]
fn shell_command(command: &str) -> Command {
    #[cfg(windows)]
    {
        let mut process = Command::new("cmd");
        process.arg("/S").arg("/C").arg(command);
        process
    }

    #[cfg(not(windows))]
    {
        let mut process = Command::new("sh");
        process.arg("-c").arg(command);
        process
    }
}

#[cfg(feature = "pipe-command")]
#[derive(Debug)]
struct CommandPipeReader {
    command: String,
    child: Child,
    stdout: ProcessChildStdout,
    status_checked: bool,
}

#[cfg(feature = "pipe-command")]
impl Read for CommandPipeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = self.stdout.read(buf)?;
        if read == 0 && !self.status_checked {
            let status = self.child.wait()?;
            self.status_checked = true;
            if !status.success() {
                return Err(io::Error::other(format!(
                    "pipe command `{}` exited with {status}",
                    self.command
                )));
            }
        }
        Ok(read)
    }
}

#[cfg(feature = "pipe-command")]
impl Drop for CommandPipeReader {
    fn drop(&mut self) {
        if self.status_checked {
            return;
        }

        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use super::{
        FileCache, LruCleanup, SecurityOptions, StreamingOpen, UrlRewrite, check_tar_format,
        is_local_url, url_to_cache_name,
    };

    #[cfg(feature = "http")]
    use std::io::{Read as _, Write as _};
    #[cfg(feature = "http")]
    use std::net::TcpListener;
    #[cfg(feature = "http")]
    use std::thread;

    #[test]
    fn cache_names_match_python_common_cases() {
        assert_eq!(
            url_to_cache_name("http://example.com/path/to/file.txt", 0),
            "file.txt"
        );
        assert_eq!(
            url_to_cache_name("http://example.com/path/to/file.txt", 1),
            "to/file.txt"
        );
        assert_eq!(
            url_to_cache_name("http://example.com/path/to/file.txt", 2),
            "path/to/file.txt"
        );
        assert_eq!(url_to_cache_name("http://example.com/", 0), "");
        assert_eq!(url_to_cache_name("file:///path/to/file.txt", 0), "file.txt");
        assert_eq!(
            url_to_cache_name("unknown://example.com/path/to/file.txt", 0),
            "unknown%3A%2F%2Fexample.com%2Fpath%2Fto%2Ffile.txt"
        );
    }

    #[test]
    fn url_rewrite_rules_apply_first_matching_prefix() {
        let rewritten = super::rewrite_url_with_rules(
            "http://example.com/test.txt",
            true,
            &[
                UrlRewrite::new("http://other.com/", "http://unused.com/").expect("valid rewrite"),
                UrlRewrite::new("http://example.com/", "http://redirected.com/")
                    .expect("valid rewrite"),
            ],
            Some("http://example.com/=http://env.com/"),
        )
        .expect("rewrite allowed");

        assert_eq!(rewritten, "http://redirected.com/test.txt");
    }

    #[test]
    fn url_rewrite_rules_require_runtime_opt_in() {
        let error = super::rewrite_url_with_rules(
            "http://example.com/test.txt",
            false,
            &[
                UrlRewrite::new("http://example.com/", "http://redirected.com/")
                    .expect("valid rewrite"),
            ],
            None,
        )
        .expect_err("rewrites should require explicit opt in");

        assert!(error.to_string().contains("allow_url_rewrites"));
    }

    #[test]
    fn streaming_open_applies_explicit_url_rewrite_rules() {
        let dir = temp_dir("url-rewrite");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("sample.txt");
        fs::write(&path, b"rewritten").expect("write sample");
        let path_url = path.to_string_lossy().to_string();
        let streaming_open = StreamingOpen::with_security(SecurityOptions {
            allow_url_rewrites: true,
            ..SecurityOptions::default()
        })
        .with_rewrite_rules([
            UrlRewrite::new("dataset://sample", &path_url).expect("valid rewrite")
        ]);

        let mut opened = streaming_open
            .open("dataset://sample")
            .expect("open rewritten URL");
        let mut data = String::new();
        std::io::Read::read_to_string(opened.reader(), &mut data).expect("read rewritten URL");

        fs::remove_dir_all(&dir).expect("remove temp dir");
        assert_eq!(opened.url(), path_url);
        assert_eq!(data, "rewritten");
    }

    #[test]
    fn streaming_open_reads_local_files() {
        let dir = temp_dir("streaming-open");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("sample.txt");
        fs::write(&path, b"hello").expect("write sample");

        let mut opened = StreamingOpen::new()
            .open(path.to_string_lossy())
            .expect("open");
        let mut data = String::new();
        std::io::Read::read_to_string(opened.reader(), &mut data).expect("read sample");

        assert_eq!(data, "hello");
        assert!(opened.local_path().is_some());
        assert!(is_local_url(path.to_string_lossy()));
        fs::remove_dir_all(&dir).expect("remove temp dir");
    }

    #[test]
    fn strict_security_blocks_local_files() {
        let opener = StreamingOpen::with_security(SecurityOptions::strict());
        let error = opener
            .open("local.tar")
            .expect_err("strict mode should reject local files");

        assert!(error.to_string().contains("unsupported URL scheme `file`"));
    }

    #[test]
    fn pipe_commands_require_runtime_opt_in() {
        let error = StreamingOpen::new()
            .open("pipe:echo blocked")
            .expect_err("default security should reject pipe commands");

        assert!(error.to_string().contains("unsupported URL scheme `pipe`"));
    }

    #[cfg(not(feature = "pipe-command"))]
    #[test]
    fn pipe_commands_require_feature_even_when_allowed() {
        let opener = StreamingOpen::with_security(SecurityOptions {
            allow_pipe_commands: true,
            ..SecurityOptions::default()
        });
        let error = opener
            .open("pipe:echo blocked")
            .expect_err("disabled feature should reject pipe commands");

        assert!(error.to_string().contains("unsupported URL scheme `pipe`"));
    }

    #[cfg(feature = "pipe-command")]
    #[test]
    fn pipe_commands_read_when_feature_and_runtime_opt_in_allow() {
        let streaming_open = StreamingOpen::with_security(SecurityOptions {
            allow_pipe_commands: true,
            ..SecurityOptions::default()
        });

        let mut opened = streaming_open
            .open("pipe:echo from pipe")
            .expect("open pipe");
        let mut data = String::new();
        std::io::Read::read_to_string(opened.reader(), &mut data).expect("read pipe");

        assert_eq!(data.trim_end_matches(['\r', '\n']), "from pipe");
        assert!(opened.local_path().is_none());
    }

    #[test]
    fn file_cache_returns_local_files_without_copying() {
        let dir = temp_dir("file-cache-local");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("sample.tar");
        fs::write(&path, tar_header()).expect("write tar-ish sample");

        let mut cache = FileCache::builder(dir.join("cache"))
            .validate_tar(false)
            .build();
        let cached = cache.get_file(path.to_string_lossy()).expect("local path");

        fs::remove_dir_all(&dir).expect("remove temp dir");
        assert_eq!(cached, path);
    }

    #[test]
    fn lru_cleanup_removes_oldest_files_first() {
        let dir = temp_dir("lru");
        fs::create_dir_all(&dir).expect("temp dir");
        for index in 0..4 {
            fs::write(dir.join(format!("{index:06}")), [0u8; 16]).expect("write cache file");
        }

        let mut cleanup = LruCleanup::new(&dir, 32).interval(None);
        cleanup
            .cleanup_by(UNIX_EPOCH + Duration::from_secs(10), |path| {
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .expect("utf-8 filename");
                let seconds = name.parse::<u64>().expect("numeric filename");
                Ok(UNIX_EPOCH + Duration::from_secs(seconds))
            })
            .expect("cleanup");

        let mut names = fs::read_dir(&dir)
            .expect("read cache dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect::<Vec<_>>();
        names.sort();
        fs::remove_dir_all(&dir).expect("remove temp dir");

        assert_eq!(names, ["000002", "000003"]);
    }

    #[test]
    fn check_tar_format_accepts_tar_magic() {
        let dir = temp_dir("tar-format");
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("sample.tar");
        fs::write(&path, tar_header()).expect("write tar-ish sample");
        let bzip2_path = dir.join("sample.tar.bz2");
        fs::write(&bzip2_path, b"BZh9").expect("write bzip2-ish sample");
        let xz_path = dir.join("sample.tar.xz");
        fs::write(&xz_path, [0xfd, b'7', b'z', b'X', b'Z', 0x00]).expect("write xz-ish sample");

        let is_tar = check_tar_format(&path).expect("format check");
        let is_bzip2 = check_tar_format(&bzip2_path).expect("format check");
        let is_xz = check_tar_format(&xz_path).expect("format check");

        fs::remove_dir_all(&dir).expect("remove temp dir");
        assert!(is_tar);
        assert!(is_bzip2);
        assert!(is_xz);
    }

    #[cfg(feature = "http")]
    #[test]
    fn file_cache_downloads_http_atomically() {
        let payload = tar_header();
        let (url, handle) = serve_once(payload);
        let dir = temp_dir("http-cache");
        fs::create_dir_all(&dir).expect("temp dir");

        let mut cache = FileCache::builder(&dir)
            .cleanup_interval(None)
            .validate_tar(true)
            .build();
        let cached = cache.get_file(&url).expect("download");
        let bytes = fs::read(&cached).expect("cached bytes");

        handle.join().expect("server thread");
        fs::remove_dir_all(&dir).expect("remove temp dir");
        assert_eq!(bytes, tar_header());
        assert!(!is_local_url(&url));
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "webdataset-rs-{name}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn tar_header() -> Vec<u8> {
        let mut data = vec![0u8; 512];
        data[257..262].copy_from_slice(b"ustar");
        data
    }

    #[cfg(feature = "http")]
    fn serve_once(payload: Vec<u8>) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let address = listener.local_addr().expect("server address");
        let url = format!("http://{address}/sample.tar");
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept connection");
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).expect("read request");
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            stream.write_all(header.as_bytes()).expect("write header");
            stream.write_all(&payload).expect("write payload");
        });
        (url, handle)
    }
}
