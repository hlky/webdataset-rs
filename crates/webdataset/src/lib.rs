//! Reads and writes `WebDataset` shards.
//!
//! `WebDataset` shards are tar archives whose entries are grouped into samples
//! by a shared basename and per-field suffixes such as `jpg`, `txt`, or
//! `json`. This crate keeps raw bytes as the stable core representation while
//! optional decoders can layer richer values on top.
//!
//! The main read path is [`WebDataset`], which expands brace patterns and URL
//! lists, opens each shard as a sequential tar stream, groups tar entries into
//! [`Sample`] values, and can decode fields with [`BasicDecoder`]. Lower-level
//! pieces such as [`SimpleShardList`], [`tarfile_samples`], [`StreamingOpen`],
//! and [`FileCache`] are available when an application needs to assemble a
//! custom pipeline.
//!
//! Writing starts with [`WriteSample`] and [`TarWriter`]. [`ShardWriter`] adds
//! rotation by sample count or payload size while preserving Python-compatible
//! entry names such as `a/b.png` for sample key `a/b` and suffix `png`.
//!
//! # Compatibility
//!
//! The crate targets format compatibility with Python `webdataset` for the
//! byte-oriented shard format: local and HTTP tar streams, gzip-compressed tar
//! streams, basename/suffix grouping, metadata skipping, extension-based
//! writing, gzip-compressed fields, `TenBin` tensors, and the basic text, integer,
//! JSON, and image decoding paths. Legacy Python-only features such as pickle,
//! `PyTorch` `.pth`, `LMDB` cache objects, and obsolete `YAML` shard specs are not
//! decoded by the core crate.
//!
//! URL rewrites and `pipe:` commands are treated as explicit capabilities.
//! They require both the corresponding feature, where applicable, and runtime
//! opt-in through [`SecurityOptions`].
//!
//! # Feature Flags
//!
//! The default feature set enables `gzip`, which supports `.tgz`, `.tar.gz`,
//! gzip tar reading and writing, and `.gz` field pre-decoding. Additional
//! additive features are:
//!
//! - `bzip2`: bzip2-compressed tar reading and writing.
//! - `xz`: xz-compressed tar reading and writing.
//! - `http`: native HTTP opening and cache downloads.
//! - `image`: decoding common image fields to [`Value::Image`].
//! - `msgpack`: `MsgPack` field encoding and decoding.
//! - `cbor`: CBOR field encoding and decoding.
//! - `numpy`: NPY/NPZ tensor encoding and decoding.
//! - `pipe-command`: opt-in `pipe:` command reads.
//!
//! # Examples
//!
//! ```no_run
//! use webdataset::{BasicDecoder, Result, WebDataset};
//!
//! # fn main() -> Result<()> {
//! let dataset = WebDataset::builder("shards-{000000..000099}.tar")
//!     .shard_shuffle_seed(100, 17)
//!     .decode(BasicDecoder::new())
//!     .build()?;
//!
//! for sample in dataset {
//!     let sample = sample?;
//!     println!("{}", sample.key());
//! }
//!
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

pub mod cache;
pub mod decode;
pub mod error;
pub mod filters;
#[cfg(feature = "numpy")]
pub mod numpy;
pub mod pipeline;
pub mod sample;
pub mod shard;
pub mod tar;
pub mod tenbin;
pub mod url;
pub mod writer;

#[doc(inline)]
pub use cache::{
    FileCache, FileCacheBuilder, LruCleanup, OpenedStream, SecurityOptions, StreamingOpen,
    UrlRewrite, check_tar_format, is_local_url, rewrite_url, url_to_cache_name,
};
#[doc(inline)]
pub use decode::{BasicDecoder, DecodedSample, ImageColor, ImageValue, Value, decode_basic};
#[doc(inline)]
pub use error::{Error, Result};
#[doc(inline)]
pub use filters::{
    Batched, DetShuffle, ErrorPolicy, HandleErrorsWith, Pipeline, RenameSpec, Shuffle, batched,
    detshuffle, extract_keys, handle_errors, handle_errors_with, map, rename, rename_keys, repeat,
    select, shuffle, to_tuple, unbatched, with_epoch,
};
#[cfg(feature = "numpy")]
#[doc(inline)]
pub use numpy::{decode_npy_tensor, decode_npz_tensors, encode_npy_tensor, encode_npz_tensors};
#[doc(inline)]
pub use pipeline::{
    CachedTarfileSamples, DecodedWebDataset, DecodedWebDatasetBuilder, SplitByNode, SplitByWorker,
    TarfileSamples, WebDataset, WebDatasetBuilder, split_by_node, split_by_worker, tarfile_samples,
    tarfile_samples_with_cache, tarfile_samples_with_cache_and_options, tarfile_samples_with_open,
    tarfile_samples_with_open_and_options, tarfile_samples_with_options,
};
#[doc(inline)]
pub use sample::{Sample, SampleKey, Suffix};
#[doc(inline)]
pub use shard::{
    DirectoryMode, DirectorySelect, DirectoryShardList, DirectoryShardListBuilder, ResampledShards,
    ResampledShardsBuilder, Shard, ShardLease, ShardMetadata, SimpleShardList, UrlSpec, open_write,
};
#[doc(inline)]
pub use tar::{
    TarEntry, TarReadOptions, base_plus_ext, read_samples, read_samples_from_opened_stream,
    read_samples_from_opened_stream_with_options, read_samples_from_reader,
    read_samples_from_reader_with_options, read_samples_with_options,
};
#[doc(inline)]
pub use tenbin::{DType, Tensor, decode_buffer as decode_tenbin, encode_buffer as encode_tenbin};
#[doc(inline)]
pub use url::expand_urls;
#[doc(inline)]
pub use writer::{
    Compression, FieldValue, ShardWriter, ShardWriterBuilder, TarWriter, TarWriterBuilder,
    WriteSample,
};
