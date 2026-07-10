//! Iterator filters and raw-sample transforms.

use std::fmt;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::{Error, Result, Sample, Suffix};

/// A small wrapper for composing iterator stages.
#[derive(Clone, Debug)]
pub struct Pipeline<I> {
    iter: I,
}

impl<I> Pipeline<I> {
    /// Creates a pipeline from an iterator.
    #[must_use]
    pub fn new(iter: I) -> Self {
        Self { iter }
    }

    /// Applies a stage to the current iterator.
    #[must_use]
    pub fn then<F, J>(self, stage: F) -> Pipeline<J>
    where
        F: FnOnce(I) -> J,
    {
        Pipeline {
            iter: stage(self.iter),
        }
    }

    /// Returns the wrapped iterator.
    #[must_use]
    pub fn into_inner(self) -> I {
        self.iter
    }
}

impl<I> From<I> for Pipeline<I> {
    fn from(iter: I) -> Self {
        Self::new(iter)
    }
}

impl<I> Iterator for Pipeline<I>
where
    I: Iterator,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next()
    }
}

/// Controls how fallible iterator stages treat errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorPolicy {
    /// Yield the first error and then stop.
    StopOnError,
    /// Drop errors and continue with later items.
    SkipErrors,
}

/// Applies an [`ErrorPolicy`] to a fallible iterator.
#[must_use]
pub fn handle_errors<I, T>(iter: I, policy: ErrorPolicy) -> HandleErrors<I::IntoIter>
where
    I: IntoIterator<Item = Result<T>>,
{
    HandleErrors {
        iter: iter.into_iter(),
        policy,
        stopped: false,
    }
}

/// Applies an [`ErrorPolicy`] and reports each error to `on_error`.
///
/// This lets applications plug in their own logging or telemetry without this
/// crate owning a global logger.
#[must_use]
pub fn handle_errors_with<I, T, F>(
    iter: I,
    policy: ErrorPolicy,
    on_error: F,
) -> HandleErrorsWith<I::IntoIter, F>
where
    I: IntoIterator<Item = Result<T>>,
    F: FnMut(&Error),
{
    HandleErrorsWith {
        iter: iter.into_iter(),
        policy,
        stopped: false,
        on_error,
    }
}

/// An iterator returned by [`handle_errors`].
#[derive(Clone, Debug)]
pub struct HandleErrors<I> {
    iter: I,
    policy: ErrorPolicy,
    stopped: bool,
}

impl<I, T> Iterator for HandleErrors<I>
where
    I: Iterator<Item = Result<T>>,
{
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.stopped {
            return None;
        }

        loop {
            match self.iter.next()? {
                Ok(item) => return Some(Ok(item)),
                Err(error) => match self.policy {
                    ErrorPolicy::StopOnError => {
                        self.stopped = true;
                        return Some(Err(error));
                    }
                    ErrorPolicy::SkipErrors => {}
                },
            }
        }
    }
}

/// An iterator returned by [`handle_errors_with`].
pub struct HandleErrorsWith<I, F> {
    iter: I,
    policy: ErrorPolicy,
    stopped: bool,
    on_error: F,
}

impl<I, F> fmt::Debug for HandleErrorsWith<I, F>
where
    I: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HandleErrorsWith")
            .field("iter", &self.iter)
            .field("policy", &self.policy)
            .field("stopped", &self.stopped)
            .finish_non_exhaustive()
    }
}

impl<I, T, F> Iterator for HandleErrorsWith<I, F>
where
    I: Iterator<Item = Result<T>>,
    F: FnMut(&Error),
{
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.stopped {
            return None;
        }

        loop {
            match self.iter.next()? {
                Ok(item) => return Some(Ok(item)),
                Err(error) => {
                    (self.on_error)(&error);
                    match self.policy {
                        ErrorPolicy::StopOnError => {
                            self.stopped = true;
                            return Some(Err(error));
                        }
                        ErrorPolicy::SkipErrors => {}
                    }
                }
            }
        }
    }
}

/// Selects items that satisfy `predicate`.
pub fn select<I, F>(iter: I, predicate: F) -> impl Iterator<Item = I::Item>
where
    I: IntoIterator,
    F: FnMut(&I::Item) -> bool,
{
    iter.into_iter().filter(predicate)
}

/// Maps items through `mapper`.
pub fn map<I, F, T>(iter: I, mapper: F) -> impl Iterator<Item = T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> T,
{
    iter.into_iter().map(mapper)
}

/// Creates a streaming shuffle with a bounded buffer.
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] if `bufsize` is zero.
pub fn shuffle<I>(
    iter: I,
    bufsize: usize,
    initial: usize,
    seed: u64,
) -> Result<Shuffle<I::IntoIter>>
where
    I: IntoIterator,
{
    if bufsize == 0 {
        return Err(Error::invalid_config(
            "shuffle buffer size must be greater than zero",
        ));
    }

    Ok(Shuffle {
        iter: iter.into_iter(),
        buf: Vec::with_capacity(bufsize),
        bufsize,
        initial: initial.min(bufsize),
        rng: StdRng::seed_from_u64(seed),
        input_done: false,
    })
}

/// A streaming shuffle iterator.
#[derive(Clone, Debug)]
pub struct Shuffle<I>
where
    I: Iterator,
{
    iter: I,
    buf: Vec<I::Item>,
    bufsize: usize,
    initial: usize,
    rng: StdRng,
    input_done: bool,
}

impl<I> Iterator for Shuffle<I>
where
    I: Iterator,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if !self.input_done {
                match self.iter.next() {
                    Some(item) => {
                        self.buf.push(item);
                        if self.buf.len() < self.bufsize {
                            match self.iter.next() {
                                Some(extra) => self.buf.push(extra),
                                None => self.input_done = true,
                            }
                        }

                        if self.buf.len() >= self.initial {
                            return self.pick();
                        }

                        continue;
                    }
                    None => self.input_done = true,
                }
            }

            return self.pick();
        }
    }
}

impl<I> Shuffle<I>
where
    I: Iterator,
{
    fn pick(&mut self) -> Option<I::Item> {
        if self.buf.is_empty() {
            return None;
        }

        let index = self.rng.gen_range(0..self.buf.len());
        Some(self.buf.swap_remove(index))
    }
}

/// A deterministic shuffle stage with epoch-specific seeds.
#[derive(Clone, Debug)]
pub struct DetShuffle {
    bufsize: usize,
    initial: usize,
    seed: u64,
    last_epoch: Option<u64>,
}

impl DetShuffle {
    /// Creates a deterministic shuffle stage.
    #[must_use]
    pub fn new(bufsize: usize, initial: usize, seed: u64) -> Self {
        Self {
            bufsize,
            initial,
            seed,
            last_epoch: None,
        }
    }

    /// Returns the last epoch used by this stage.
    #[must_use]
    pub fn epoch(&self) -> i64 {
        self.last_epoch
            .and_then(|epoch| i64::try_from(epoch).ok())
            .unwrap_or(-1)
    }

    /// Shuffles `iter` using `seed + epoch`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if the buffer size is zero.
    pub fn run<I>(&mut self, iter: I) -> Result<Shuffle<I::IntoIter>>
    where
        I: IntoIterator,
    {
        let epoch = self.last_epoch.map_or(0, |epoch| epoch.saturating_add(1));
        self.last_epoch = Some(epoch);
        let seed = self.seed.wrapping_add(epoch);
        shuffle(iter, self.bufsize, self.initial, seed)
    }
}

/// Creates a deterministic shuffle stage.
#[must_use]
pub fn detshuffle(bufsize: usize, initial: usize, seed: u64) -> DetShuffle {
    DetShuffle::new(bufsize, initial, seed)
}

/// Groups items into batches.
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] if `batch_size` is zero.
pub fn batched<I>(iter: I, batch_size: usize, partial: bool) -> Result<Batched<I::IntoIter>>
where
    I: IntoIterator,
{
    if batch_size == 0 {
        return Err(Error::invalid_config(
            "batch size must be greater than zero",
        ));
    }

    Ok(Batched {
        iter: iter.into_iter(),
        batch_size,
        partial,
    })
}

/// An iterator returned by [`batched`].
#[derive(Clone, Debug)]
pub struct Batched<I> {
    iter: I,
    batch_size: usize,
    partial: bool,
}

impl<I> Iterator for Batched<I>
where
    I: Iterator,
{
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut batch = Vec::with_capacity(self.batch_size);
        for _ in 0..self.batch_size {
            match self.iter.next() {
                Some(item) => batch.push(item),
                None => break,
            }
        }

        (batch.len() == self.batch_size || (self.partial && !batch.is_empty())).then_some(batch)
    }
}

/// Flattens batches back into individual items.
pub fn unbatched<I, T>(iter: I) -> impl Iterator<Item = T>
where
    I: IntoIterator,
    I::Item: IntoIterator<Item = T>,
{
    iter.into_iter().flatten()
}

/// Repeats a finite item collection `times` times.
pub fn repeat<I>(iter: I, times: usize) -> impl Iterator<Item = I::Item>
where
    I: IntoIterator,
    I::Item: Clone,
{
    let items = iter.into_iter().collect::<Vec<_>>();
    (0..times).flat_map(move |_| items.clone().into_iter())
}

/// Repeats a finite item collection until `length` items have been yielded.
pub fn with_epoch<I>(iter: I, length: usize) -> impl Iterator<Item = I::Item>
where
    I: IntoIterator,
    I::Item: Clone,
{
    let items = iter.into_iter().collect::<Vec<_>>();
    (0..length).filter_map(move |index| {
        if items.is_empty() {
            None
        } else {
            Some(items[index % items.len()].clone())
        }
    })
}

/// Renames raw sample fields.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RenameSpec {
    output: Suffix,
    inputs: FieldSpec,
}

impl RenameSpec {
    /// Creates a rename mapping from output suffix to input alternatives.
    ///
    /// # Errors
    ///
    /// Returns an error when any suffix is invalid.
    pub fn new(output: impl AsRef<str>, inputs: impl AsRef<str>) -> Result<Self> {
        Ok(Self {
            output: Suffix::new(output.as_ref())?,
            inputs: FieldSpec::parse(inputs.as_ref())?,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FieldSpec {
    alternatives: Vec<Suffix>,
}

impl FieldSpec {
    fn parse(spec: &str) -> Result<Self> {
        let alternatives = spec
            .split(';')
            .map(Suffix::new)
            .collect::<Result<Vec<_>>>()?;

        Ok(Self { alternatives })
    }

    fn names(&self) -> Vec<String> {
        self.alternatives.iter().map(ToString::to_string).collect()
    }
}

/// Extracts raw fields from samples into byte tuples.
///
/// # Errors
///
/// Returns an error when a requested suffix is invalid.
pub fn to_tuple<I, S>(
    samples: I,
    fields: impl IntoIterator<Item = S>,
) -> Result<impl Iterator<Item = Result<Vec<Vec<u8>>>>>
where
    I: IntoIterator<Item = Sample>,
    S: AsRef<str>,
{
    let specs = parse_field_specs(fields)?;

    Ok(samples
        .into_iter()
        .map(move |sample| tuple_from_sample(&sample, &specs)))
}

/// Renames fields in raw samples.
///
/// # Errors
///
/// Returns an error when a requested suffix is invalid.
pub fn rename<I>(
    samples: I,
    specs: impl IntoIterator<Item = RenameSpec>,
    keep: bool,
) -> impl Iterator<Item = Result<Sample>>
where
    I: IntoIterator<Item = Sample>,
{
    let specs = specs.into_iter().collect::<Vec<_>>();
    samples
        .into_iter()
        .map(move |sample| rename_sample(&sample, &specs, keep))
}

/// Extracts fields whose suffixes match glob-like patterns.
pub fn extract_keys<I, S>(
    samples: I,
    patterns: impl IntoIterator<Item = S>,
    duplicate_is_error: bool,
    ignore_missing: bool,
) -> impl Iterator<Item = Result<Vec<Vec<u8>>>>
where
    I: IntoIterator<Item = Sample>,
    S: AsRef<str>,
{
    let patterns = patterns
        .into_iter()
        .map(|pattern| pattern.as_ref().to_owned())
        .collect::<Vec<_>>();

    samples.into_iter().map(move |sample| {
        extract_from_sample(&sample, &patterns, duplicate_is_error, ignore_missing)
    })
}

/// Renames fields by glob-like suffix patterns.
pub fn rename_keys<I>(
    samples: I,
    specs: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    keep_unselected: bool,
    must_match: bool,
    duplicate_is_error: bool,
) -> impl Iterator<Item = Result<Sample>>
where
    I: IntoIterator<Item = Sample>,
{
    let specs = specs
        .into_iter()
        .map(|(output, pattern)| (output.as_ref().to_owned(), pattern.as_ref().to_owned()))
        .collect::<Vec<_>>();

    samples.into_iter().map(move |sample| {
        rename_keys_in_sample(
            &sample,
            &specs,
            keep_unselected,
            must_match,
            duplicate_is_error,
        )
    })
}

fn parse_field_specs<S>(fields: impl IntoIterator<Item = S>) -> Result<Vec<FieldSpec>>
where
    S: AsRef<str>,
{
    fields
        .into_iter()
        .flat_map(|field| {
            field
                .as_ref()
                .split_whitespace()
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .map(|field| FieldSpec::parse(&field))
        .collect()
}

fn tuple_from_sample(sample: &Sample, specs: &[FieldSpec]) -> Result<Vec<Vec<u8>>> {
    specs.iter().map(|spec| first_field(sample, spec)).collect()
}

fn first_field(sample: &Sample, spec: &FieldSpec) -> Result<Vec<u8>> {
    for suffix in &spec.alternatives {
        if let Some(value) = sample.field_cloned(suffix) {
            return Ok(value);
        }
    }

    Err(Error::missing_field(sample.key().as_str(), spec.names()))
}

fn rename_sample(sample: &Sample, specs: &[RenameSpec], keep: bool) -> Result<Sample> {
    let mut renamed = sample.empty_like();
    if keep {
        for (suffix, data) in sample.fields() {
            if specs
                .iter()
                .any(|spec| spec.inputs.alternatives.iter().any(|input| input == suffix))
            {
                continue;
            }
            renamed.insert(suffix.clone(), data.to_vec())?;
        }
    }

    for spec in specs {
        renamed.insert(spec.output.clone(), first_field(sample, &spec.inputs)?)?;
    }

    Ok(renamed)
}

fn extract_from_sample(
    sample: &Sample,
    patterns: &[String],
    duplicate_is_error: bool,
    ignore_missing: bool,
) -> Result<Vec<Vec<u8>>> {
    let mut result = Vec::new();
    for pattern in patterns {
        let alternatives = pattern.split(';').collect::<Vec<_>>();
        let matches = matching_suffixes(sample, &alternatives);

        if matches.is_empty() {
            if ignore_missing {
                continue;
            }
            return Err(Error::missing_field(
                sample.key().as_str(),
                alternatives.iter().map(ToString::to_string).collect(),
            ));
        }

        if matches.len() > 1 && duplicate_is_error {
            return Err(Error::duplicate_match(sample.key().as_str(), pattern));
        }

        result.push(
            sample
                .field_cloned(matches[0])
                .expect("matched suffix must exist in sample"),
        );
    }

    Ok(result)
}

fn rename_keys_in_sample(
    sample: &Sample,
    specs: &[(String, String)],
    keep_unselected: bool,
    must_match: bool,
    duplicate_is_error: bool,
) -> Result<Sample> {
    let mut renamed = sample.empty_like();
    let mut matched = vec![false; specs.len()];

    for (suffix, data) in sample.fields() {
        let mut output = None;
        for (index, (name, pattern)) in specs.iter().enumerate().rev() {
            if glob_matches(pattern, suffix.as_str()) {
                matched[index] = true;
                output = Some(name.as_str());
                break;
            }
        }

        match output {
            Some(name) => {
                let suffix = Suffix::new(name)?;
                if renamed.field(&suffix).is_some() {
                    if duplicate_is_error {
                        return Err(Error::duplicate_suffix(sample.key().as_str(), name));
                    }
                } else {
                    renamed.insert(suffix, data.to_vec())?;
                }
            }
            None if keep_unselected => renamed.insert(suffix.clone(), data.to_vec())?,
            None => {}
        }
    }

    if must_match && matched.iter().any(|is_matched| !is_matched) {
        let missing = specs
            .iter()
            .zip(matched)
            .filter(|(_, is_matched)| !is_matched)
            .map(|((_, pattern), _)| pattern.clone())
            .collect();
        return Err(Error::missing_field(sample.key().as_str(), missing));
    }

    Ok(renamed)
}

fn matching_suffixes<'a>(sample: &'a Sample, patterns: &[&str]) -> Vec<&'a Suffix> {
    sample
        .suffixes()
        .filter(|suffix| {
            patterns
                .iter()
                .any(|pattern| glob_matches(pattern, suffix.as_str()))
        })
        .collect()
}

fn glob_matches(pattern: &str, text: &str) -> bool {
    let pattern = pattern.strip_prefix('.').unwrap_or(pattern);
    wildcard_match(pattern.as_bytes(), text.as_bytes())
}

fn wildcard_match(pattern: &[u8], text: &[u8]) -> bool {
    let mut pattern_index = 0usize;
    let mut text_index = 0usize;
    let mut star_index = None;
    let mut match_index = 0usize;

    while text_index < text.len() {
        if pattern_index < pattern.len()
            && (pattern[pattern_index] == b'?' || pattern[pattern_index] == text[text_index])
        {
            pattern_index += 1;
            text_index += 1;
        } else if pattern_index < pattern.len() && pattern[pattern_index] == b'*' {
            star_index = Some(pattern_index);
            match_index = text_index;
            pattern_index += 1;
        } else if let Some(star) = star_index {
            pattern_index = star + 1;
            match_index += 1;
            text_index = match_index;
        } else {
            return false;
        }
    }

    while pattern_index < pattern.len() && pattern[pattern_index] == b'*' {
        pattern_index += 1;
    }

    pattern_index == pattern.len()
}

#[cfg(test)]
mod tests {
    use super::{
        ErrorPolicy, RenameSpec, batched, detshuffle, extract_keys, handle_errors, rename,
        rename_keys, repeat, select, shuffle, to_tuple, unbatched, with_epoch,
    };
    use crate::{Sample, SampleKey, Suffix};

    fn sample() -> Sample {
        let mut sample = Sample::new(
            SampleKey::new("10").expect("valid key"),
            "sample.tgz".to_owned(),
            None,
        );
        sample
            .insert(Suffix::new("png").expect("valid suffix"), b"image".to_vec())
            .expect("unique suffix");
        sample
            .insert(Suffix::new("cls").expect("valid suffix"), b"0".to_vec())
            .expect("unique suffix");
        sample
    }

    #[test]
    fn select_filters_items() {
        let selected = select(0..10, |value| value % 2 == 0).collect::<Vec<_>>();

        assert_eq!(selected, [0, 2, 4, 6, 8]);
    }

    #[test]
    fn shuffle_preserves_items() {
        let shuffled = shuffle(0..100, 20, 10, 17)
            .expect("valid shuffle")
            .collect::<Vec<_>>();

        assert_eq!(shuffled.len(), 100);
        assert_ne!(shuffled, (0..100).collect::<Vec<_>>());
        let mut sorted = shuffled;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn deterministic_shuffle_advances_epoch() {
        let mut first = detshuffle(10, 10, 0);
        let mut second = detshuffle(10, 10, 0);

        let first_epoch = first
            .run(0..100)
            .expect("valid shuffle")
            .collect::<Vec<_>>();
        let second_epoch = second
            .run(0..100)
            .expect("valid shuffle")
            .collect::<Vec<_>>();
        let second_next = second
            .run(0..100)
            .expect("valid shuffle")
            .collect::<Vec<_>>();
        let first_next = first
            .run(0..100)
            .expect("valid shuffle")
            .collect::<Vec<_>>();

        assert_eq!(first_epoch, second_epoch);
        assert_ne!(second_next, second_epoch);
        assert_eq!(first_next, second_next);
        assert_eq!(second.epoch(), 1);
    }

    #[test]
    fn batched_keeps_partial_final_batch() {
        let batches = batched(0..10, 3, true)
            .expect("valid batch size")
            .collect::<Vec<_>>();

        assert_eq!(
            batches,
            [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8], vec![9]]
        );
    }

    #[test]
    fn batched_can_drop_partial_final_batch() {
        let batches = batched(0..10, 3, false)
            .expect("valid batch size")
            .collect::<Vec<_>>();

        assert_eq!(batches, [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]]);
    }

    #[test]
    fn unbatched_flattens_batches() {
        let flattened = unbatched([vec![1, 2], vec![3]]).collect::<Vec<_>>();

        assert_eq!(flattened, [1, 2, 3]);
    }

    #[test]
    fn repeat_replays_finite_items() {
        let repeated = repeat([1, 2], 3).collect::<Vec<_>>();

        assert_eq!(repeated, [1, 2, 1, 2, 1, 2]);
    }

    #[test]
    fn with_epoch_cycles_to_length() {
        let epoch = with_epoch([1, 2], 5).collect::<Vec<_>>();

        assert_eq!(epoch, [1, 2, 1, 2, 1]);
    }

    #[test]
    fn error_policy_skips_errors() {
        let items = [Ok(1), Err(crate::Error::invalid_config("bad")), Ok(3)];
        let handled = handle_errors(items, ErrorPolicy::SkipErrors)
            .collect::<Result<Vec<_>, _>>()
            .expect("errors skipped");

        assert_eq!(handled, [1, 3]);
    }

    #[test]
    fn to_tuple_extracts_alternatives() {
        let tuples = to_tuple([sample()], ["jpg;png", "cls"])
            .expect("valid tuple specs")
            .collect::<Result<Vec<_>, _>>()
            .expect("fields exist");

        assert_eq!(tuples, [vec![b"image".to_vec(), b"0".to_vec()]]);
    }

    #[test]
    fn rename_can_drop_unselected_fields() {
        let specs = [RenameSpec::new("image", "png").expect("valid rename")];
        let renamed = rename([sample()], specs, false)
            .collect::<Result<Vec<_>, _>>()
            .expect("rename succeeds");
        let suffixes = renamed[0]
            .suffixes()
            .map(ToString::to_string)
            .collect::<Vec<_>>();

        assert_eq!(suffixes, ["image"]);
    }

    #[test]
    fn extract_keys_supports_globs_and_dot_prefixes() {
        let extracted = extract_keys([sample()], [".p*", "cls"], true, false)
            .collect::<Result<Vec<_>, _>>()
            .expect("patterns match");

        assert_eq!(extracted, [vec![b"image".to_vec(), b"0".to_vec()]]);
    }

    #[test]
    fn rename_keys_requires_matches() {
        let result = rename_keys([sample()], [("image", "missing*")], false, true, true)
            .collect::<Result<Vec<_>, _>>();

        result.expect_err("missing pattern should error");
    }
}
