//! User-facing dataset pipeline helpers.

use std::vec;

use crate::cache::{FileCache, StreamingOpen};
use crate::filters::shuffle;
use crate::tar::{TarReadOptions, read_samples_from_opened_stream_with_options};
use crate::{BasicDecoder, DecodedSample, Result, Sample, Shard, SimpleShardList};

/// Splits shard URLs across an explicit worker group.
///
/// # Errors
///
/// Returns [`crate::Error::InvalidConfig`] when `num_workers` is zero or
/// `worker_id` is outside the worker group.
pub fn split_by_worker<I>(
    shards: I,
    worker_id: usize,
    num_workers: usize,
) -> Result<SplitByWorker<I::IntoIter>>
where
    I: IntoIterator<Item = Shard>,
{
    validate_split(worker_id, num_workers, "worker")?;
    Ok(SplitByWorker {
        inner: SplitByIndex::new(shards, worker_id, num_workers),
    })
}

/// Splits shard URLs across an explicit node group.
///
/// # Errors
///
/// Returns [`crate::Error::InvalidConfig`] when `num_nodes` is zero or
/// `node_id` is outside the node group.
pub fn split_by_node<I>(
    shards: I,
    node_id: usize,
    num_nodes: usize,
) -> Result<SplitByNode<I::IntoIter>>
where
    I: IntoIterator<Item = Shard>,
{
    validate_split(node_id, num_nodes, "node")?;
    Ok(SplitByNode {
        inner: SplitByIndex::new(shards, node_id, num_nodes),
    })
}

/// An iterator returned by [`split_by_worker`].
#[derive(Clone, Debug)]
pub struct SplitByWorker<I>
where
    I: Iterator<Item = Shard>,
{
    inner: SplitByIndex<I>,
}

impl<I> Iterator for SplitByWorker<I>
where
    I: Iterator<Item = Shard>,
{
    type Item = Shard;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}

/// An iterator returned by [`split_by_node`].
#[derive(Clone, Debug)]
pub struct SplitByNode<I>
where
    I: Iterator<Item = Shard>,
{
    inner: SplitByIndex<I>,
}

impl<I> Iterator for SplitByNode<I>
where
    I: Iterator<Item = Shard>,
{
    type Item = Shard;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}

#[derive(Clone, Debug)]
struct SplitByIndex<I>
where
    I: Iterator<Item = Shard>,
{
    iter: std::iter::Enumerate<I>,
    index: usize,
    count: usize,
}

impl<I> SplitByIndex<I>
where
    I: Iterator<Item = Shard>,
{
    fn new(
        shards: impl IntoIterator<IntoIter = I, Item = Shard>,
        index: usize,
        count: usize,
    ) -> Self {
        Self {
            iter: shards.into_iter().enumerate(),
            index,
            count,
        }
    }
}

impl<I> Iterator for SplitByIndex<I>
where
    I: Iterator<Item = Shard>,
{
    type Item = Shard;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (index, shard) = self.iter.next()?;
            if index % self.count == self.index {
                return Some(shard);
            }
        }
    }
}

fn validate_split(index: usize, count: usize, name: &str) -> Result<()> {
    if count == 0 {
        return Err(crate::Error::invalid_config(format!(
            "number of {name}s must be greater than zero"
        )));
    }
    if index >= count {
        return Err(crate::Error::invalid_config(format!(
            "{name} id must be smaller than number of {name}s"
        )));
    }

    Ok(())
}

/// Turns shard URLs into raw samples by reading tar streams.
#[must_use]
pub fn tarfile_samples<I>(shards: I) -> TarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    tarfile_samples_with_open(shards, StreamingOpen::new())
}

/// Turns shard URLs into raw samples using explicit read options.
#[must_use]
pub fn tarfile_samples_with_options<I>(
    shards: I,
    read_options: TarReadOptions,
) -> TarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    tarfile_samples_with_open_and_options(shards, StreamingOpen::new(), read_options)
}

/// Turns shard URLs into raw samples using an explicit opener.
#[must_use]
pub fn tarfile_samples_with_open<I>(
    shards: I,
    streaming_open: StreamingOpen,
) -> TarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    tarfile_samples_with_open_and_options(shards, streaming_open, TarReadOptions::default())
}

/// Turns shard URLs into raw samples using an explicit opener and read options.
#[must_use]
pub fn tarfile_samples_with_open_and_options<I>(
    shards: I,
    streaming_open: StreamingOpen,
    read_options: TarReadOptions,
) -> TarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    TarfileSamples {
        shards: shards.into_iter(),
        streaming_open,
        read_options,
        current: Vec::new().into_iter(),
    }
}

/// Turns shard URLs into raw samples using a file cache.
#[must_use]
pub fn tarfile_samples_with_cache<I>(
    shards: I,
    file_cache: FileCache,
) -> CachedTarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    tarfile_samples_with_cache_and_options(shards, file_cache, TarReadOptions::default())
}

/// Turns shard URLs into raw samples using a file cache and read options.
#[must_use]
pub fn tarfile_samples_with_cache_and_options<I>(
    shards: I,
    file_cache: FileCache,
    read_options: TarReadOptions,
) -> CachedTarfileSamples<I::IntoIter>
where
    I: IntoIterator<Item = Shard>,
{
    CachedTarfileSamples {
        shards: shards.into_iter(),
        file_cache,
        read_options,
        current: Vec::new().into_iter(),
    }
}

/// An iterator that streams samples from a sequence of shards.
#[derive(Debug)]
pub struct TarfileSamples<I>
where
    I: Iterator<Item = Shard>,
{
    shards: I,
    streaming_open: StreamingOpen,
    read_options: TarReadOptions,
    current: vec::IntoIter<Sample>,
}

impl<I> Iterator for TarfileSamples<I>
where
    I: Iterator<Item = Shard>,
{
    type Item = Result<Sample>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(sample) = self.current.next() {
                return Some(Ok(sample));
            }

            let shard = self.shards.next()?;
            let opened = match self.streaming_open.open(shard.url()) {
                Ok(opened) => opened,
                Err(error) => return Some(Err(error)),
            };
            match read_samples_from_opened_stream_with_options(opened, self.read_options) {
                Ok(samples) => self.current = samples.into_iter(),
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

/// An iterator that reads samples through a [`FileCache`].
#[derive(Debug)]
pub struct CachedTarfileSamples<I>
where
    I: Iterator<Item = Shard>,
{
    shards: I,
    file_cache: FileCache,
    read_options: TarReadOptions,
    current: vec::IntoIter<Sample>,
}

impl<I> Iterator for CachedTarfileSamples<I>
where
    I: Iterator<Item = Shard>,
{
    type Item = Result<Sample>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(sample) = self.current.next() {
                return Some(Ok(sample));
            }

            let shard = self.shards.next()?;
            let opened = match self.file_cache.open(shard.url()) {
                Ok(opened) => opened,
                Err(error) => return Some(Err(error)),
            };
            match read_samples_from_opened_stream_with_options(opened, self.read_options) {
                Ok(samples) => self.current = samples.into_iter(),
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

/// A builder for [`WebDataset`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WebDatasetBuilder {
    source: ShardSource,
    stages: Vec<ShardStage>,
    streaming_open: StreamingOpen,
    read_options: TarReadOptions,
}

impl WebDatasetBuilder {
    /// Uses an explicit streaming opener.
    #[must_use]
    pub fn streaming_open(mut self, streaming_open: StreamingOpen) -> Self {
        self.streaming_open = streaming_open;
        self
    }

    /// Sets low-level tar read options.
    #[must_use]
    pub fn read_options(mut self, read_options: TarReadOptions) -> Self {
        self.read_options = read_options;
        self
    }

    /// Enables or disables Python-style metadata entry skipping.
    #[must_use]
    pub fn skip_meta(mut self, skip_meta: bool) -> Self {
        self.read_options = self.read_options.skip_meta(skip_meta);
        self
    }

    /// Adds a shard-shuffle stage with seed `0`.
    #[must_use]
    pub fn shard_shuffle(self, bufsize: usize) -> Self {
        self.shard_shuffle_seed(bufsize, 0)
    }

    /// Adds a shard-shuffle stage with an explicit seed.
    #[must_use]
    pub fn shard_shuffle_seed(self, bufsize: usize, seed: u64) -> Self {
        self.shard_shuffle_with_initial(bufsize, bufsize, seed)
    }

    /// Adds a shard-shuffle stage with explicit warm-up size and seed.
    #[must_use]
    pub fn shard_shuffle_with_initial(mut self, bufsize: usize, initial: usize, seed: u64) -> Self {
        self.stages.push(ShardStage::Shuffle(ShardShuffle {
            bufsize,
            initial,
            seed,
        }));
        self
    }

    /// Adds an explicit worker split stage.
    #[must_use]
    pub fn split_by_worker(mut self, worker_id: usize, num_workers: usize) -> Self {
        self.stages.push(ShardStage::Split(WorkerSplit {
            worker_id,
            num_workers,
        }));
        self
    }

    /// Adds an explicit node split stage.
    #[must_use]
    pub fn split_by_node(mut self, node_id: usize, num_nodes: usize) -> Self {
        self.stages
            .push(ShardStage::SplitNode(NodeSplit { node_id, num_nodes }));
        self
    }

    /// Builds a raw sample dataset.
    ///
    /// # Errors
    ///
    /// Returns an error when URL expansion or shard-stage validation fails.
    pub fn build(self) -> Result<WebDataset> {
        let Self {
            source,
            stages,
            streaming_open,
            read_options,
        } = self;
        let shards = prepare_shards(&source, stages)?;

        Ok(WebDataset {
            inner: WebDatasetInner::Streaming(tarfile_samples_with_open_and_options(
                shards,
                streaming_open,
                read_options,
            )),
        })
    }

    /// Builds a raw sample dataset that reads shards through a file cache.
    ///
    /// # Errors
    ///
    /// Returns an error when URL expansion or shard-stage validation fails.
    /// Per-shard cache download and read failures are yielded while iterating.
    pub fn build_with_cache(self, file_cache: FileCache) -> Result<WebDataset> {
        let Self {
            source,
            stages,
            read_options,
            ..
        } = self;
        let shards = prepare_shards(&source, stages)?;

        Ok(WebDataset {
            inner: WebDatasetInner::Cached(tarfile_samples_with_cache_and_options(
                shards,
                file_cache,
                read_options,
            )),
        })
    }

    /// Adds a basic decoding layer to the dataset.
    #[must_use]
    pub fn decode(self, decoder: BasicDecoder) -> DecodedWebDatasetBuilder {
        DecodedWebDatasetBuilder {
            builder: self,
            decoder,
        }
    }
}

/// A raw `WebDataset` sample iterator.
#[derive(Debug)]
pub struct WebDataset {
    inner: WebDatasetInner,
}

#[derive(Debug)]
enum WebDatasetInner {
    Streaming(TarfileSamples<vec::IntoIter<Shard>>),
    Cached(CachedTarfileSamples<vec::IntoIter<Shard>>),
}

impl WebDataset {
    /// Creates a builder from a URL pattern.
    #[must_use]
    pub fn builder(pattern: impl AsRef<str>) -> WebDatasetBuilder {
        WebDatasetBuilder {
            source: ShardSource::Pattern(pattern.as_ref().to_owned()),
            stages: Vec::new(),
            streaming_open: StreamingOpen::new(),
            read_options: TarReadOptions::default(),
        }
    }

    /// Creates a builder from already-expanded shard URLs.
    #[must_use]
    pub fn from_urls(urls: impl IntoIterator<Item = impl Into<String>>) -> WebDatasetBuilder {
        WebDatasetBuilder {
            source: ShardSource::Urls(urls.into_iter().map(Into::into).collect()),
            stages: Vec::new(),
            streaming_open: StreamingOpen::new(),
            read_options: TarReadOptions::default(),
        }
    }

    /// Creates a raw dataset directly from a URL pattern.
    ///
    /// # Errors
    ///
    /// Returns an error when URL expansion fails or the shard list is empty.
    pub fn from_pattern(pattern: impl AsRef<str>) -> Result<Self> {
        Self::builder(pattern).build()
    }

    /// Adds a basic decoding layer to this raw dataset.
    #[must_use]
    pub fn decode(self, decoder: BasicDecoder) -> DecodedWebDataset {
        DecodedWebDataset { raw: self, decoder }
    }
}

impl Iterator for WebDataset {
    type Item = Result<Sample>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            WebDatasetInner::Streaming(samples) => samples.next(),
            WebDatasetInner::Cached(samples) => samples.next(),
        }
    }
}

/// A builder for a decoded [`WebDataset`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedWebDatasetBuilder {
    builder: WebDatasetBuilder,
    decoder: BasicDecoder,
}

impl DecodedWebDatasetBuilder {
    /// Builds a decoded sample dataset.
    ///
    /// # Errors
    ///
    /// Returns an error when raw dataset construction fails.
    pub fn build(self) -> Result<DecodedWebDataset> {
        Ok(self.builder.build()?.decode(self.decoder))
    }

    /// Builds a decoded sample dataset that reads shards through a file cache.
    ///
    /// # Errors
    ///
    /// Returns an error when raw dataset construction fails.
    pub fn build_with_cache(self, file_cache: FileCache) -> Result<DecodedWebDataset> {
        Ok(self
            .builder
            .build_with_cache(file_cache)?
            .decode(self.decoder))
    }
}

/// A decoded `WebDataset` sample iterator.
#[derive(Debug)]
pub struct DecodedWebDataset {
    raw: WebDataset,
    decoder: BasicDecoder,
}

impl Iterator for DecodedWebDataset {
    type Item = Result<DecodedSample>;

    fn next(&mut self) -> Option<Self::Item> {
        let sample = match self.raw.next()? {
            Ok(sample) => sample,
            Err(error) => return Some(Err(error)),
        };
        Some(self.decoder.decode_sample(&sample))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ShardSource {
    Pattern(String),
    Urls(Vec<String>),
}

impl ShardSource {
    fn shards(&self) -> Result<Vec<Shard>> {
        let shard_list = match self {
            Self::Pattern(pattern) => SimpleShardList::from_pattern(pattern)?,
            Self::Urls(urls) => SimpleShardList::from_urls(urls.clone())?,
        };
        Ok(shard_list.iter().collect())
    }
}

fn prepare_shards(source: &ShardSource, stages: Vec<ShardStage>) -> Result<Vec<Shard>> {
    let mut shards = source.shards()?;
    for stage in stages {
        shards = stage.apply(shards)?;
    }
    Ok(shards)
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ShardStage {
    Shuffle(ShardShuffle),
    Split(WorkerSplit),
    SplitNode(NodeSplit),
}

impl ShardStage {
    fn apply(&self, shards: Vec<Shard>) -> Result<Vec<Shard>> {
        match self {
            Self::Shuffle(config) => {
                Ok(shuffle(shards, config.bufsize, config.initial, config.seed)?.collect())
            }
            Self::Split(config) => {
                Ok(split_by_worker(shards, config.worker_id, config.num_workers)?.collect())
            }
            Self::SplitNode(config) => {
                Ok(split_by_node(shards, config.node_id, config.num_nodes)?.collect())
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ShardShuffle {
    bufsize: usize,
    initial: usize,
    seed: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct WorkerSplit {
    worker_id: usize,
    num_workers: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NodeSplit {
    node_id: usize,
    num_nodes: usize,
}
