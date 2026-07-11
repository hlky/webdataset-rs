//! Tar writers for raw `WebDataset` samples.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(feature = "bzip2")]
use bzip2::Compression as Bzip2Level;
#[cfg(feature = "bzip2")]
use bzip2::write::BzEncoder;
#[cfg(feature = "gzip")]
use flate2::Compression as GzipLevel;
#[cfg(feature = "gzip")]
use flate2::write::GzEncoder;
#[cfg(feature = "xz")]
use xz2::write::XzEncoder;

use crate::tenbin::{self, Tensor};
use crate::{Error, Result, Sample, SampleKey, Suffix};

/// Output compression for tar shards.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Compression {
    /// Choose compression from the output path.
    Auto,
    /// Write an uncompressed tar stream.
    None,
    /// Write a gzip-compressed tar stream.
    Gzip,
    /// Write a bzip2-compressed tar stream.
    Bzip2,
    /// Write an xz-compressed tar stream.
    Xz,
}

/// A field value accepted by [`TarWriter`].
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    /// Raw bytes are written unchanged unless the field suffix ends in `.gz`.
    Bytes(Vec<u8>),
    /// Text is UTF-8 encoded before writing.
    Text(String),
    /// A structured value encoded according to the field suffix.
    Json(serde_json::Value),
    /// A structured value encoded as `MessagePack`.
    MsgPack(serde_json::Value),
    /// A structured value encoded as CBOR.
    Cbor(serde_json::Value),
    /// A tensor encoded according to the field suffix.
    Tensor(Tensor),
    /// Multiple tensors encoded according to the field suffix.
    Tensors(Vec<Tensor>),
    /// Named tensors encoded as an `.npz` archive.
    Npz(BTreeMap<String, Tensor>),
}

impl FieldValue {
    fn encode(&self, field: &Suffix) -> Result<Vec<u8>> {
        let mut data = match self {
            Self::Bytes(data) => data.clone(),
            Self::Text(text) => text.as_bytes().to_vec(),
            Self::Json(value) => encode_structured_field(field, value)?,
            Self::MsgPack(value) => encode_msgpack_field(field, value)?,
            Self::Cbor(value) => encode_cbor_field(field, value)?,
            Self::Tensor(tensor) => encode_tensor_field(field, tensor)?,
            Self::Tensors(tensors) => encode_tensors_field(field, tensors)?,
            Self::Npz(tensors) => encode_npz_field(field, tensors)?,
        };

        if Path::new(field.as_str())
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
        {
            data = gzip_field(field, &data)?;
        }

        Ok(data)
    }

    /// Creates a `MessagePack` field value.
    #[must_use]
    pub fn msgpack(value: serde_json::Value) -> Self {
        Self::MsgPack(value)
    }

    /// Creates a CBOR field value.
    #[must_use]
    pub fn cbor(value: serde_json::Value) -> Self {
        Self::Cbor(value)
    }

    /// Creates an NPY tensor field value.
    #[must_use]
    pub fn npy(tensor: Tensor) -> Self {
        Self::Tensor(tensor)
    }

    /// Creates a `TenBin` tensor field value.
    #[must_use]
    pub fn tensors(tensors: Vec<Tensor>) -> Self {
        Self::Tensors(tensors)
    }

    /// Creates an NPZ tensor field value.
    #[must_use]
    pub fn npz(tensors: BTreeMap<String, Tensor>) -> Self {
        Self::Npz(tensors)
    }
}

impl From<Vec<u8>> for FieldValue {
    fn from(value: Vec<u8>) -> Self {
        Self::Bytes(value)
    }
}

impl From<&[u8]> for FieldValue {
    fn from(value: &[u8]) -> Self {
        Self::Bytes(value.to_vec())
    }
}

impl From<String> for FieldValue {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for FieldValue {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<serde_json::Value> for FieldValue {
    fn from(value: serde_json::Value) -> Self {
        Self::Json(value)
    }
}

impl From<Tensor> for FieldValue {
    fn from(value: Tensor) -> Self {
        Self::Tensor(value)
    }
}

impl From<Vec<Tensor>> for FieldValue {
    fn from(value: Vec<Tensor>) -> Self {
        Self::Tensors(value)
    }
}

fn encode_structured_field(field: &Suffix, value: &serde_json::Value) -> Result<Vec<u8>> {
    match structured_field_format(field) {
        StructuredFormat::Json => serde_json::to_vec(value)
            .map_err(|source| Error::encode(field.as_str(), source.to_string())),
        StructuredFormat::MsgPack => encode_msgpack_field(field, value),
        StructuredFormat::Cbor => encode_cbor_field(field, value),
        StructuredFormat::Unknown => Err(Error::encode(
            field.as_str(),
            "structured values require a json, jsn, mp, msgpack, msg, or cbor suffix",
        )),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StructuredFormat {
    Json,
    MsgPack,
    Cbor,
    Unknown,
}

fn structured_field_format(field: &Suffix) -> StructuredFormat {
    let suffix = field.as_str();
    let without_gzip = suffix.strip_suffix(".gz").unwrap_or(suffix);
    match without_gzip
        .rsplit('.')
        .next()
        .unwrap_or(without_gzip)
        .to_ascii_lowercase()
        .as_str()
    {
        "json" | "jsn" => StructuredFormat::Json,
        "mp" | "msgpack" | "msg" => StructuredFormat::MsgPack,
        "cbor" => StructuredFormat::Cbor,
        _ => StructuredFormat::Unknown,
    }
}

fn encode_tensor_field(field: &Suffix, tensor: &Tensor) -> Result<Vec<u8>> {
    match tensor_field_format(field) {
        TensorFormat::Npy => encode_npy_field(field, tensor),
        TensorFormat::TenBin => tenbin::encode_buffer(std::slice::from_ref(tensor))
            .map_err(|source| Error::encode(field.as_str(), source.to_string())),
        TensorFormat::Unknown => Err(Error::encode(
            field.as_str(),
            "tensor values require an npy, ten, tenbin, or tb suffix",
        )),
    }
}

fn encode_tensors_field(field: &Suffix, tensors: &[Tensor]) -> Result<Vec<u8>> {
    match tensor_field_format(field) {
        TensorFormat::Npy => {
            let [tensor] = tensors else {
                return Err(Error::encode(
                    field.as_str(),
                    "npy fields must contain exactly one tensor",
                ));
            };
            encode_npy_field(field, tensor)
        }
        TensorFormat::TenBin => tenbin::encode_buffer(tensors)
            .map_err(|source| Error::encode(field.as_str(), source.to_string())),
        TensorFormat::Unknown => Err(Error::encode(
            field.as_str(),
            "tensor values require an npy, ten, tenbin, or tb suffix",
        )),
    }
}

fn encode_npz_field(field: &Suffix, tensors: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    if !field_extension_eq(field, "npz") {
        return Err(Error::encode(
            field.as_str(),
            "npz values require an npz suffix",
        ));
    }
    encode_npz_tensors_field(field, tensors)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TensorFormat {
    Npy,
    TenBin,
    Unknown,
}

fn tensor_field_format(field: &Suffix) -> TensorFormat {
    let suffix = field.as_str();
    let without_gzip = suffix.strip_suffix(".gz").unwrap_or(suffix);
    match without_gzip
        .rsplit('.')
        .next()
        .unwrap_or(without_gzip)
        .to_ascii_lowercase()
        .as_str()
    {
        "npy" => TensorFormat::Npy,
        "ten" | "tenbin" | "tb" => TensorFormat::TenBin,
        _ => TensorFormat::Unknown,
    }
}

fn field_extension_eq(field: &Suffix, extension: &str) -> bool {
    let suffix = field.as_str();
    let without_gzip = suffix.strip_suffix(".gz").unwrap_or(suffix);
    without_gzip
        .rsplit('.')
        .next()
        .unwrap_or(without_gzip)
        .eq_ignore_ascii_case(extension)
}

#[cfg(feature = "numpy")]
fn encode_npy_field(field: &Suffix, tensor: &Tensor) -> Result<Vec<u8>> {
    crate::numpy::encode_npy_tensor(tensor)
        .map_err(|source| Error::encode(field.as_str(), source.to_string()))
}

#[cfg(not(feature = "numpy"))]
fn encode_npy_field(field: &Suffix, _tensor: &Tensor) -> Result<Vec<u8>> {
    Err(Error::encode(
        field.as_str(),
        "numpy feature is not enabled",
    ))
}

#[cfg(feature = "numpy")]
fn encode_npz_tensors_field(field: &Suffix, tensors: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    crate::numpy::encode_npz_tensors(tensors)
        .map_err(|source| Error::encode(field.as_str(), source.to_string()))
}

#[cfg(not(feature = "numpy"))]
fn encode_npz_tensors_field(
    field: &Suffix,
    _tensors: &BTreeMap<String, Tensor>,
) -> Result<Vec<u8>> {
    Err(Error::encode(
        field.as_str(),
        "numpy feature is not enabled",
    ))
}

#[cfg(feature = "msgpack")]
fn encode_msgpack_field(field: &Suffix, value: &serde_json::Value) -> Result<Vec<u8>> {
    rmp_serde::to_vec(value).map_err(|source| Error::encode(field.as_str(), source.to_string()))
}

#[cfg(not(feature = "msgpack"))]
fn encode_msgpack_field(field: &Suffix, _value: &serde_json::Value) -> Result<Vec<u8>> {
    Err(Error::encode(
        field.as_str(),
        "msgpack feature is not enabled",
    ))
}

#[cfg(feature = "cbor")]
fn encode_cbor_field(field: &Suffix, value: &serde_json::Value) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    ciborium::ser::into_writer(value, &mut data)
        .map_err(|source| Error::encode(field.as_str(), source.to_string()))?;
    Ok(data)
}

#[cfg(not(feature = "cbor"))]
fn encode_cbor_field(field: &Suffix, _value: &serde_json::Value) -> Result<Vec<u8>> {
    Err(Error::encode(field.as_str(), "cbor feature is not enabled"))
}

/// A sample prepared for writing.
#[derive(Clone, Debug, PartialEq)]
pub struct WriteSample {
    key: SampleKey,
    fields: BTreeMap<Suffix, FieldValue>,
}

impl WriteSample {
    /// Creates an empty writable sample.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidKey`] if `key` is not a valid sample key.
    pub fn new(key: impl AsRef<str>) -> Result<Self> {
        Ok(Self {
            key: SampleKey::new(key.as_ref())?,
            fields: BTreeMap::new(),
        })
    }

    /// Inserts a field value.
    ///
    /// # Errors
    ///
    /// Returns an error when `suffix` is invalid or already present.
    pub fn insert(&mut self, suffix: impl AsRef<str>, value: impl Into<FieldValue>) -> Result<()> {
        let suffix = Suffix::new(suffix.as_ref())?;
        if self.fields.contains_key(&suffix) {
            return Err(Error::duplicate_suffix(self.key.as_str(), suffix.as_str()));
        }
        self.fields.insert(suffix, value.into());
        Ok(())
    }

    /// Returns the sample key.
    #[must_use]
    pub fn key(&self) -> &SampleKey {
        &self.key
    }

    /// Iterates over field suffixes and values in deterministic suffix order.
    pub fn fields(&self) -> impl Iterator<Item = (&Suffix, &FieldValue)> {
        self.fields.iter()
    }
}

impl TryFrom<&Sample> for WriteSample {
    type Error = Error;

    fn try_from(sample: &Sample) -> Result<Self> {
        let mut writable = Self::new(sample.key().as_str())?;
        for (suffix, data) in sample.fields() {
            writable.insert(suffix.as_str(), data)?;
        }
        Ok(writable)
    }
}

/// Builds a [`TarWriter`] for a filesystem path.
#[derive(Clone, Debug)]
pub struct TarWriterBuilder {
    path: PathBuf,
    compression: Compression,
    keep_meta: bool,
    mode: u32,
    user: String,
    group: String,
    mtime: Option<u64>,
}

impl TarWriterBuilder {
    /// Creates a builder for `path`.
    #[must_use]
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            compression: Compression::Auto,
            keep_meta: false,
            mode: 0o444,
            user: "bigdata".to_owned(),
            group: "bigdata".to_owned(),
            mtime: None,
        }
    }

    /// Sets output compression.
    #[must_use]
    pub fn compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Keeps metadata fields whose suffix starts with `_`.
    #[must_use]
    pub fn keep_meta(mut self, keep_meta: bool) -> Self {
        self.keep_meta = keep_meta;
        self
    }

    /// Sets the tar entry mode.
    #[must_use]
    pub fn mode(mut self, mode: u32) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the tar entry user name.
    #[must_use]
    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.user = user.into();
        self
    }

    /// Sets the tar entry group name.
    #[must_use]
    pub fn group(mut self, group: impl Into<String>) -> Self {
        self.group = group.into();
        self
    }

    /// Sets a fixed modification time for reproducible output.
    #[must_use]
    pub fn mtime(mut self, mtime: u64) -> Self {
        self.mtime = Some(mtime);
        self
    }

    /// Opens the writer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the output file cannot be created.
    pub fn build(self) -> Result<TarWriter<File>> {
        let compression = self.resolve_compression()?;
        let file =
            File::create(&self.path).map_err(|source| Error::io("creating tar shard", source))?;
        Ok(self.build_from_writer_with_compression(file, compression))
    }

    /// Opens the writer as a boxed stream.
    ///
    /// This supports `-` as standard output in addition to filesystem paths.
    ///
    /// # Errors
    ///
    /// Returns an error when compression is not enabled for the chosen path, the
    /// output stream cannot be opened, or the URL kind is not writable.
    pub fn build_boxed(self) -> Result<TarWriter<Box<dyn Write>>> {
        let compression = self.resolve_compression()?;
        let writer = crate::shard::open_write(self.path.to_string_lossy())?;
        Ok(self.build_from_writer_with_compression(writer, compression))
    }

    /// Opens the writer around an existing output stream.
    ///
    /// Compression is resolved from this builder in the same way as [`Self::build`].
    /// This lets callers compose buffering, hashing, or other [`Write`] adapters
    /// while retaining the builder's tar metadata and compression options.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured compression is not enabled.
    pub fn build_from_writer<W: Write>(self, writer: W) -> Result<TarWriter<W>> {
        let compression = self.resolve_compression()?;
        Ok(self.build_from_writer_with_compression(writer, compression))
    }

    fn resolve_compression(&self) -> Result<Compression> {
        match self.compression {
            Compression::Auto if path_uses_gzip(&self.path) => Self::require_gzip(&self.path),
            Compression::Auto if path_uses_bzip2(&self.path) => Self::require_bzip2(&self.path),
            Compression::Auto if path_uses_xz(&self.path) => Self::require_xz(&self.path),
            Compression::Gzip => Self::require_gzip(&self.path),
            Compression::Bzip2 => Self::require_bzip2(&self.path),
            Compression::Xz => Self::require_xz(&self.path),
            Compression::Auto | Compression::None => Ok(Compression::None),
        }
    }

    fn require_gzip(path: &Path) -> Result<Compression> {
        gzip_compression(path)
    }

    fn require_bzip2(path: &Path) -> Result<Compression> {
        bzip2_compression(path)
    }

    fn require_xz(path: &Path) -> Result<Compression> {
        xz_compression(path)
    }

    fn build_from_writer_with_compression<W: Write>(
        self,
        writer: W,
        compression: Compression,
    ) -> TarWriter<W> {
        TarWriter::new(writer, compression, self.options())
    }
}

#[cfg_attr(
    feature = "gzip",
    expect(
        clippy::unnecessary_wraps,
        reason = "without the gzip feature, gzip requests return an unsupported-feature error"
    )
)]
fn gzip_compression(path: &Path) -> Result<Compression> {
    #[cfg(feature = "gzip")]
    {
        let _ = path;
        Ok(Compression::Gzip)
    }
    #[cfg(not(feature = "gzip"))]
    {
        Err(Error::unsupported_url(path.display().to_string(), "gzip"))
    }
}

#[cfg_attr(
    feature = "bzip2",
    expect(
        clippy::unnecessary_wraps,
        reason = "without the bzip2 feature, bzip2 requests return an unsupported-feature error"
    )
)]
fn bzip2_compression(path: &Path) -> Result<Compression> {
    #[cfg(feature = "bzip2")]
    {
        let _ = path;
        Ok(Compression::Bzip2)
    }
    #[cfg(not(feature = "bzip2"))]
    {
        Err(Error::unsupported_url(path.display().to_string(), "bzip2"))
    }
}

#[cfg_attr(
    feature = "xz",
    expect(
        clippy::unnecessary_wraps,
        reason = "without the xz feature, xz requests return an unsupported-feature error"
    )
)]
fn xz_compression(path: &Path) -> Result<Compression> {
    #[cfg(feature = "xz")]
    {
        let _ = path;
        Ok(Compression::Xz)
    }
    #[cfg(not(feature = "xz"))]
    {
        Err(Error::unsupported_url(path.display().to_string(), "xz"))
    }
}

impl TarWriterBuilder {
    fn options(&self) -> TarWriterOptions {
        TarWriterOptions {
            keep_meta: self.keep_meta,
            mode: self.mode,
            user: self.user.clone(),
            group: self.group.clone(),
            mtime: self.mtime,
        }
    }
}

#[derive(Clone, Debug)]
struct TarWriterOptions {
    keep_meta: bool,
    mode: u32,
    user: String,
    group: String,
    mtime: Option<u64>,
}

enum Sink<W: Write> {
    Plain(W),
    #[cfg(feature = "bzip2")]
    Bzip2(BzEncoder<W>),
    #[cfg(feature = "gzip")]
    Gzip(GzEncoder<W>),
    #[cfg(feature = "xz")]
    Xz(XzEncoder<W>),
}

impl<W: Write> Sink<W> {
    fn new(writer: W, compression: Compression) -> Self {
        match compression {
            Compression::Auto | Compression::None => Self::Plain(writer),
            Compression::Bzip2 => {
                #[cfg(feature = "bzip2")]
                {
                    Self::Bzip2(BzEncoder::new(writer, Bzip2Level::default()))
                }
                #[cfg(not(feature = "bzip2"))]
                {
                    Self::Plain(writer)
                }
            }
            Compression::Gzip => {
                #[cfg(feature = "gzip")]
                {
                    Self::Gzip(GzEncoder::new(writer, GzipLevel::default()))
                }
                #[cfg(not(feature = "gzip"))]
                {
                    Self::Plain(writer)
                }
            }
            Compression::Xz => {
                #[cfg(feature = "xz")]
                {
                    Self::Xz(XzEncoder::new(writer, 6))
                }
                #[cfg(not(feature = "xz"))]
                {
                    Self::Plain(writer)
                }
            }
        }
    }

    fn try_finish(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(writer) => writer.flush(),
            #[cfg(feature = "bzip2")]
            Self::Bzip2(writer) => {
                writer.try_finish()?;
                writer.get_mut().flush()
            }
            #[cfg(feature = "gzip")]
            Self::Gzip(writer) => {
                writer.try_finish()?;
                writer.get_mut().flush()
            }
            #[cfg(feature = "xz")]
            Self::Xz(writer) => {
                writer.try_finish()?;
                writer.get_mut().flush()
            }
        }
    }

    fn into_inner(self) -> io::Result<W> {
        let mut writer = match self {
            Self::Plain(writer) => writer,
            #[cfg(feature = "bzip2")]
            Self::Bzip2(writer) => writer.finish()?,
            #[cfg(feature = "gzip")]
            Self::Gzip(writer) => writer.finish()?,
            #[cfg(feature = "xz")]
            Self::Xz(writer) => writer.finish()?,
        };
        writer.flush()?;
        Ok(writer)
    }
}

impl<W: Write> Write for Sink<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(writer) => writer.write(buf),
            #[cfg(feature = "bzip2")]
            Self::Bzip2(writer) => writer.write(buf),
            #[cfg(feature = "gzip")]
            Self::Gzip(writer) => writer.write(buf),
            #[cfg(feature = "xz")]
            Self::Xz(writer) => writer.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(writer) => writer.flush(),
            #[cfg(feature = "bzip2")]
            Self::Bzip2(writer) => writer.flush(),
            #[cfg(feature = "gzip")]
            Self::Gzip(writer) => writer.flush(),
            #[cfg(feature = "xz")]
            Self::Xz(writer) => writer.flush(),
        }
    }
}

/// Writes `WebDataset` samples to a tar stream.
pub struct TarWriter<W: Write> {
    archive: Option<::tar::Builder<Sink<W>>>,
    options: TarWriterOptions,
    finished: bool,
}

impl<W: Write> fmt::Debug for TarWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TarWriter")
            .field("options", &self.options)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl TarWriter<File> {
    /// Creates a path-based writer builder.
    #[must_use]
    pub fn builder(path: impl AsRef<Path>) -> TarWriterBuilder {
        TarWriterBuilder::new(path)
    }
}

impl<W: Write> TarWriter<W> {
    fn new(writer: W, compression: Compression, options: TarWriterOptions) -> Self {
        Self {
            archive: Some(::tar::Builder::new(Sink::new(writer, compression))),
            options,
            finished: false,
        }
    }

    /// Creates a writer around an existing stream.
    #[must_use]
    pub fn from_writer(writer: W) -> Self {
        Self::new(
            writer,
            Compression::None,
            TarWriterOptions {
                keep_meta: false,
                mode: 0o444,
                user: "bigdata".to_owned(),
                group: "bigdata".to_owned(),
                mtime: None,
            },
        )
    }

    /// Writes one sample and returns the total payload bytes written.
    ///
    /// # Errors
    ///
    /// Returns an error when field encoding fails or the tar stream cannot be
    /// written.
    pub fn write(&mut self, sample: &WriteSample) -> Result<u64> {
        let mut total = 0u64;
        for (suffix, value) in sample.fields() {
            if !self.options.keep_meta && suffix.as_str().starts_with('_') {
                continue;
            }

            let data = value.encode(suffix)?;
            self.append_field(sample.key(), suffix, &data)?;
            total = total.saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
        }

        Ok(total)
    }

    /// Writes one raw sample and returns the total payload bytes written.
    ///
    /// # Errors
    ///
    /// Returns an error when field encoding fails or the tar stream cannot be
    /// written.
    pub fn write_raw(&mut self, sample: &Sample) -> Result<u64> {
        self.write(&WriteSample::try_from(sample)?)
    }

    /// Finishes the tar stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the tar or compression footer cannot be
    /// written.
    pub fn finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }

        let archive = self.archive_mut()?;
        archive
            .finish()
            .map_err(|source| Error::io("finishing tar shard", source))?;
        archive
            .get_mut()
            .try_finish()
            .map_err(|source| Error::io("finishing tar compression", source))?;
        self.finished = true;
        Ok(())
    }

    /// Finishes the tar stream and returns the underlying output stream.
    ///
    /// This writes the tar footer, finishes any configured compression stream,
    /// and flushes an uncompressed stream before returning it. Unlike dropping
    /// the writer, all finalization failures are returned to the caller.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the tar footer, compression footer, or output
    /// stream cannot be written or flushed.
    pub fn into_inner(mut self) -> Result<W> {
        let archive = self
            .archive
            .take()
            .ok_or_else(|| Error::invalid_config("tar writer stream has already been consumed"))?;
        let sink = archive
            .into_inner()
            .map_err(|source| Error::io("finishing tar shard", source))?;
        let writer = sink
            .into_inner()
            .map_err(|source| Error::io("finishing tar compression", source))?;
        self.finished = true;
        Ok(writer)
    }

    fn append_field(&mut self, key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<()> {
        let name = format!("{}.{}", key.as_str(), suffix.as_str());
        let mut header = ::tar::Header::new_ustar();
        header
            .set_path(&name)
            .map_err(|source| Error::io("setting tar entry path", source))?;
        header.set_size(u64::try_from(data.len()).unwrap_or(u64::MAX));
        header.set_mode(self.options.mode);
        header.set_mtime(self.options.mtime.unwrap_or_else(current_unix_time));
        header
            .set_username(&self.options.user)
            .map_err(|source| Error::io("setting tar entry user", source))?;
        header
            .set_groupname(&self.options.group)
            .map_err(|source| Error::io("setting tar entry group", source))?;
        header.set_cksum();

        self.archive_mut()?
            .append(&header, data)
            .map_err(|source| Error::io("writing tar entry", source))
    }

    fn archive_mut(&mut self) -> Result<&mut ::tar::Builder<Sink<W>>> {
        self.archive
            .as_mut()
            .ok_or_else(|| Error::invalid_config("tar writer stream has already been consumed"))
    }
}

impl<W: Write> Drop for TarWriter<W> {
    fn drop(&mut self) {
        if self.archive.is_some() {
            let _ = self.finish();
        }
    }
}

/// Builds a rotating shard writer.
#[derive(Clone, Debug)]
pub struct ShardWriterBuilder {
    pattern: String,
    maxcount: usize,
    maxsize: u64,
    start_shard: usize,
    writer: TarWriterBuilder,
}

impl ShardWriterBuilder {
    /// Creates a shard writer builder.
    #[must_use]
    pub fn new(pattern: impl Into<String>) -> Self {
        let pattern = pattern.into();
        Self {
            writer: TarWriterBuilder::new(format_shard_name(&pattern, 0)),
            pattern,
            maxcount: 100_000,
            maxsize: 3_000_000_000,
            start_shard: 0,
        }
    }

    /// Sets the maximum sample count per shard.
    #[must_use]
    pub fn maxcount(mut self, maxcount: usize) -> Self {
        self.maxcount = maxcount;
        self
    }

    /// Sets the maximum payload size per shard.
    #[must_use]
    pub fn maxsize(mut self, maxsize: u64) -> Self {
        self.maxsize = maxsize;
        self
    }

    /// Sets the starting shard index.
    #[must_use]
    pub fn start_shard(mut self, start_shard: usize) -> Self {
        self.start_shard = start_shard;
        self
    }

    /// Sets output compression for each shard.
    #[must_use]
    pub fn compression(mut self, compression: Compression) -> Self {
        self.writer = self.writer.compression(compression);
        self
    }

    /// Keeps metadata fields whose suffix starts with `_`.
    #[must_use]
    pub fn keep_meta(mut self, keep_meta: bool) -> Self {
        self.writer = self.writer.keep_meta(keep_meta);
        self
    }

    /// Sets the tar entry mode.
    #[must_use]
    pub fn mode(mut self, mode: u32) -> Self {
        self.writer = self.writer.mode(mode);
        self
    }

    /// Sets the tar entry user name.
    #[must_use]
    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.writer = self.writer.user(user);
        self
    }

    /// Sets the tar entry group name.
    #[must_use]
    pub fn group(mut self, group: impl Into<String>) -> Self {
        self.writer = self.writer.group(group);
        self
    }

    /// Sets a fixed modification time for reproducible output.
    #[must_use]
    pub fn mtime(mut self, mtime: u64) -> Self {
        self.writer = self.writer.mtime(mtime);
        self
    }

    /// Opens the shard writer.
    ///
    /// # Errors
    ///
    /// Returns an error when the first shard cannot be created.
    pub fn build(self) -> Result<ShardWriter> {
        if self.maxcount == 0 {
            return Err(Error::invalid_config("maxcount must be greater than zero"));
        }
        if self.maxsize == 0 {
            return Err(Error::invalid_config("maxsize must be greater than zero"));
        }

        let mut writer = ShardWriter {
            pattern: self.pattern,
            maxcount: self.maxcount,
            maxsize: self.maxsize,
            next_shard: self.start_shard,
            count: 0,
            size: 0,
            writer_template: self.writer,
            current: None,
        };
        writer.next_stream()?;
        Ok(writer)
    }
}

/// Writes samples to a rotating set of shards.
#[derive(Debug)]
pub struct ShardWriter {
    pattern: String,
    maxcount: usize,
    maxsize: u64,
    next_shard: usize,
    count: usize,
    size: u64,
    writer_template: TarWriterBuilder,
    current: Option<TarWriter<File>>,
}

impl ShardWriter {
    /// Creates a rotating shard writer builder.
    #[must_use]
    pub fn builder(pattern: impl Into<String>) -> ShardWriterBuilder {
        ShardWriterBuilder::new(pattern)
    }

    /// Writes one sample, rotating first when limits have been reached.
    ///
    /// # Errors
    ///
    /// Returns an error when a shard cannot be created or written.
    pub fn write(&mut self, sample: &WriteSample) -> Result<()> {
        if self.current.is_none() || self.count >= self.maxcount || self.size >= self.maxsize {
            self.next_stream()?;
        }

        let Some(writer) = self.current.as_mut() else {
            return Err(Error::invalid_config("shard writer is closed"));
        };
        let size = writer.write(sample)?;
        self.count += 1;
        self.size = self.size.saturating_add(size);
        Ok(())
    }

    /// Finishes the active shard.
    ///
    /// # Errors
    ///
    /// Returns an error when the tar stream cannot be finished.
    pub fn finish(&mut self) -> Result<()> {
        if let Some(writer) = &mut self.current {
            writer.finish()?;
        }
        self.current = None;
        Ok(())
    }

    fn next_stream(&mut self) -> Result<()> {
        self.finish()?;
        let path = format_shard_name(&self.pattern, self.next_shard);
        self.next_shard += 1;
        let builder = TarWriterBuilder {
            path: PathBuf::from(path),
            ..self.writer_template.clone()
        };
        self.current = Some(builder.build()?);
        self.count = 0;
        self.size = 0;
        Ok(())
    }
}

impl Drop for ShardWriter {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn path_uses_gzip(path: &Path) -> bool {
    let path = path.to_string_lossy();
    path.ends_with(".tgz") || path.ends_with(".tar.gz") || path.ends_with(".gz")
}

fn path_uses_bzip2(path: &Path) -> bool {
    let path = path.to_string_lossy();
    path.ends_with(".tbz")
        || path.ends_with(".tbz2")
        || path.ends_with(".tar.bz2")
        || path.ends_with(".bz2")
}

fn path_uses_xz(path: &Path) -> bool {
    let path = path.to_string_lossy();
    path.ends_with(".txz") || path.ends_with(".tar.xz") || path.ends_with(".xz")
}

fn current_unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[cfg(feature = "gzip")]
fn gzip_field(field: &Suffix, data: &[u8]) -> Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), GzipLevel::default());
    encoder
        .write_all(data)
        .map_err(|source| Error::io("compressing gzip field", source))?;
    encoder
        .finish()
        .map_err(|source| Error::encode(field.as_str(), source.to_string()))
}

#[cfg(not(feature = "gzip"))]
fn gzip_field(field: &Suffix, _data: &[u8]) -> Result<Vec<u8>> {
    Err(Error::unsupported_url(field.as_str(), "gzip"))
}

fn format_shard_name(pattern: &str, index: usize) -> String {
    let Some(percent) = pattern.find('%') else {
        return format!("{pattern}{index}");
    };
    let after_percent = &pattern[percent + 1..];
    let Some(d_index) = after_percent.find('d') else {
        return format!("{pattern}{index}");
    };
    let format_spec = &after_percent[..d_index];
    let width = format_spec
        .strip_prefix('0')
        .and_then(|digits| digits.parse::<usize>().ok())
        .unwrap_or(0);
    let before = &pattern[..percent];
    let after = &after_percent[d_index + 1..];

    if width == 0 {
        format!("{before}{index}{after}")
    } else {
        format!("{before}{index:0width$}{after}")
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::{Compression, ShardWriter, TarWriter, WriteSample};
    #[cfg(all(feature = "msgpack", feature = "cbor"))]
    use crate::{BasicDecoder, Value};
    use crate::{Suffix, read_samples};

    fn temp_path(name: &str) -> std::path::PathBuf {
        let unique = format!(
            "webdataset-rs-{name}-{}-{}.tar",
            std::process::id(),
            super::current_unix_time()
        );
        std::env::temp_dir().join(unique)
    }

    #[test]
    fn tar_writer_round_trips_raw_fields() {
        let path = temp_path("writer");
        let mut sample = WriteSample::new("a").expect("valid key");
        sample.insert("txt", "hello").expect("valid field");
        sample.insert("cls", "3").expect("valid field");
        sample
            .insert("json", json!({"a": 1}))
            .expect("valid JSON field");

        let mut writer = TarWriter::builder(&path)
            .compression(Compression::None)
            .mtime(0)
            .build()
            .expect("writer opens");
        writer.write(&sample).expect("sample writes");
        writer.finish().expect("writer finishes");

        let samples = read_samples(path.to_string_lossy()).expect("written tar reads");
        fs::remove_file(&path).expect("remove temp tar");

        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].key().as_str(), "a");
        assert_eq!(
            samples[0].field(&Suffix::new("txt").expect("valid suffix")),
            Some(&b"hello"[..])
        );
        assert_eq!(
            samples[0].field(&Suffix::new("cls").expect("valid suffix")),
            Some(&b"3"[..])
        );
    }

    #[test]
    fn shard_writer_rotates_by_count() {
        let dir = std::env::temp_dir();
        let pattern = dir
            .join(format!(
                "webdataset-rs-shards-{}-%04d.tar",
                std::process::id()
            ))
            .to_string_lossy()
            .to_string();
        let mut writer = ShardWriter::builder(pattern.clone())
            .maxcount(2)
            .mtime(0)
            .build()
            .expect("shard writer opens");

        for index in 0..5 {
            let mut sample = WriteSample::new(index.to_string()).expect("valid key");
            sample.insert("txt", "hello").expect("valid field");
            writer.write(&sample).expect("sample writes");
        }
        writer.finish().expect("writer finishes");

        for shard in 0..3 {
            let path = super::format_shard_name(&pattern, shard);
            assert!(std::path::Path::new(&path).is_file());
            fs::remove_file(path).expect("remove shard");
        }
    }

    #[cfg(all(feature = "msgpack", feature = "cbor"))]
    #[test]
    fn tar_writer_encodes_structured_binary_fields_by_suffix() {
        let path = temp_path("structured-writer");
        let mut sample = WriteSample::new("a").expect("valid key");
        sample
            .insert("mp", json!({"a": 1}))
            .expect("valid msgpack field");
        sample
            .insert("cbor", json!({"b": true}))
            .expect("valid cbor field");

        let mut writer = TarWriter::builder(&path)
            .compression(Compression::None)
            .mtime(0)
            .build()
            .expect("writer opens");
        writer.write(&sample).expect("sample writes");
        writer.finish().expect("writer finishes");

        let samples = read_samples(path.to_string_lossy()).expect("written tar reads");
        fs::remove_file(&path).expect("remove temp tar");
        let decoded = BasicDecoder::new()
            .decode_sample(samples.first().expect("sample exists"))
            .expect("sample decodes");

        assert!(matches!(
            decoded.field(&Suffix::new("mp").expect("valid suffix")),
            Some(Value::MsgPack(value)) if value["a"] == 1
        ));
        assert!(matches!(
            decoded.field(&Suffix::new("cbor").expect("valid suffix")),
            Some(Value::Cbor(value)) if value["b"] == true
        ));
    }
}
