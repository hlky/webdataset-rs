# webdataset-rs Plan

This plan is based on the Python package in `../webdataset`, its tests in
`../webdataset/tests`, and the installed package in `../.venv`.

## Goal

Build an idiomatic Rust implementation of the WebDataset format and common
streaming workflows:

- Read local and remote WebDataset shards as sequential tar streams.
- Group tar members into samples by basename and extension.
- Transform samples through composable streaming filters.
- Write samples and rotating shard sets compatible with Python `webdataset`.
- Provide optional decoders and interop layers without making the core crate
  depend on Python, PyTorch, or heavyweight native libraries.

The Rust version should preserve format compatibility, not mirror Python's
implementation mechanically.

## Source Map

Important Python modules:

- `tariterators.py`: low-level tar streaming, file selection/renaming, sample
  grouping, EOF shard boundaries.
- `shardlists.py`: brace expansion, environment substitution, simple shard
  lists, resampled shards, directory-based shard queues, YAML shard specs.
- `gopen.py`: URL opening for local files, stdin/stdout, shell pipes, curl,
  cloud-tool command wrappers, URL rewriting, security mode.
- `cache.py`: streaming open, file cache, URL-to-cache-name, LRU cleanup,
  tar/gzip validation.
- `filters.py`: shuffle, deterministic shuffle, select, map, rename,
  to-tuple, batching, key extraction/renaming, extension decoding, memory/LMDB
  cache.
- `autodecode.py`: gzip pre-decoding, basic decoders, image handlers, TenBin,
  optional pickle/torch/msgpack/cbor/numpy handling.
- `writer.py`: `TarWriter`, `ShardWriter`, extension-based encoding, gzip
  field compression, reproducible metadata.
- `pipeline.py` and `compat.py`: user-facing pipeline composition and
  `WebDataset` convenience constructor.
- `tenbin.py`: binary tensor format used by `.ten` and `.tb`.

Primary test parity sources:

- `test_pipeline.py`, `test_compat.py`: end-to-end reader and filter behavior.
- `test_writer.py`: tar writer, gzip fields, shard rotation, TenBin.
- `test_cache.py`, `test_gopen.py`, `test_security.py`: I/O and security.
- `test_filters.py`, `test_shuffles.py`, `test_shardlists.py`: filter and
  shard-list edge cases.
- `test_decode.py`: decoder shape/type behavior.

## Proposed Workspace

Start with a Cargo workspace even if there is only one library initially:

```text
Cargo.toml
crates/
  webdataset/
    Cargo.toml
    src/
      lib.rs
      cache.rs
      decode.rs
      filters.rs
      gopen.rs
      pipeline.rs
      sample.rs
      shard.rs
      tar.rs
      tenbin.rs
      writer.rs
  webdataset-cli/        # optional, phase 4+
  webdataset-py/         # optional PyO3 bindings, phase 5+
tests/
  data/
```

Keep essential public items in `webdataset`'s crate root and group the rest by
domain. Avoid glob re-exports and duplicate public paths.

## Dependency Direction

Core crate default features should build out of the box:

- `tar` for archive read/write.
- `flate2` for gzip tar streams and `.gz` field decoding.
- `thiserror` or hand-written error structs for typed library errors.
- `rand` for shuffling/resampling.
- `serde`, `serde_json`, `serde_yaml` behind additive features if needed for
  user-visible decoded values and shard specs.
- `reqwest` or `ureq` behind an `http` feature, or keep HTTP command-backed in
  the CLI layer. Prefer native Rust HTTP for library use.
- `image` behind an `image` feature.
- `ndarray` and `npyz` or equivalent behind `ndarray`/`numpy` features.
- `rmp-serde` and `ciborium` behind `msgpack`/`cbor` features.
- `pyo3` only in `webdataset-py`.

Feature rules:

- `default = ["gzip"]` is reasonable.
- Features must be additive. Enabling one feature must not remove API.
- Unsafe pipe execution should be opt-in, for example `pipe-command`, and also
  require runtime configuration.

## Core Types

Use strong types at the boundary:

- `UrlSpec`: local path, stdin/stdout marker, URL, pipe command.
- `Shard`: `{ url, local_path, metadata }`.
- `TarEntry`: `{ name, data, source_url, local_path }`.
- `Sample`: ordered or indexed mapping from suffix/key to bytes or decoded
  values, with explicit `key`, `url`, and optional `local_path`.
- `SampleKey` and `Suffix`: validated newtypes for grouping invariants.
- `Error` plus focused variants or sub-errors for open, cache, tar, decode,
  write, and config failures.

For decoded values, use an enum rather than `serde_json::Value` everywhere:

```rust
pub enum Value {
    Bytes(Vec<u8>),
    Text(String),
    Int(i64),
    Json(serde_json::Value),
    Image(ImageValue),
    Tensor(TensorValue),
}
```

The read path should expose both raw samples and decoded samples. Raw bytes are
the stable core API; decoders are layered on top.

## Public API Sketch

Reader:

```rust
let ds = WebDataset::builder("shards-{000000..000999}.tar")
    .shard_shuffle(100)
    .split_by_worker(worker_id, num_workers)
    .decode(Decoder::basic())
    .build()?;

for sample in ds {
    let sample = sample?;
}
```

Pipeline:

```rust
let pipeline = Pipeline::from(SimpleShardList::new(urls)?)
    .then(split_by_worker(worker_id, num_workers))
    .then(tarfile_samples())
    .then(shuffle(1000).seed(17))
    .then(rename().field("image", "jpg;png"))
    .then(to_tuple(["image", "json"]));
```

Writer:

```rust
let mut writer = TarWriter::builder("out.tar")
    .mtime(0)
    .encoder(Encoder::basic())
    .build()?;

writer.write(sample)?;
```

Use builders for complex setup and validate in `.build()`.

## Implementation Phases

### Phase 0: Scaffold

- Create workspace, `webdataset` library crate, basic CI commands, README, and
  license notes.
- Add crate-level docs explaining format compatibility and feature flags.
- Add `Error`/`Result` types and test fixture plumbing.
- Copy or reference Python testdata from `../webdataset/testdata` without
  modifying the Python repo.

Done when `cargo test`, `cargo fmt`, and `cargo clippy` run on an empty but
well-structured crate.

### Phase 1: Raw Reading MVP

- Implement brace expansion and `::` URL list expansion.
- Implement `SimpleShardList`.
- Implement local file opener and stdin support.
- Implement streaming tar iteration with gzip-compressed tar support.
- Implement metadata skipping rules:
  - skip top-level `__name__` style metadata;
  - honor `skip_meta`;
  - preserve `__url__` and optional `__local_path__`.
- Implement grouping by `base_plus_ext`:
  - split basename from all extensions;
  - lowercase suffixes by default;
  - yield current sample on key change and shard EOF;
  - error on duplicate suffix in one sample.

Done when Rust can read `../webdataset/testdata/sample.tgz` and match Python's
sample count and raw keys.

### Phase 2: Filters and Pipeline

- Build iterator-based stages for `shuffle`, deterministic shuffle, `select`,
  `map`, `rename`, `to_tuple`, `extract_keys`, `rename_keys`, `batched`,
  `unbatched`, `repeat`, and `with_epoch`.
- Preserve observable Python behavior where it matters, including partial final
  batches and seeded deterministic shuffle.
- Model exception handlers as Rust error policies:
  - `StopOnError`;
  - `SkipErrors`;
  - optional logging policy.
- Avoid global mutable security or seed state. Pass configuration explicitly.

Done when parity tests cover `test_filters.py`, `test_shuffles.py`, and the raw
pipeline portions of `test_pipeline.py`.

### Phase 3: Writing

- Implement `TarWriter` with extension-based encoding.
- Match Python tar entry names: `__key__ = "a/b"`, key `png` -> `a/b.png`.
- Sort sample keys before writing.
- Skip metadata keys by default, with `keep_meta` option.
- Support `.tar`, `.tgz`, `.tar.gz`, `.bz2`, and `.xz` where dependencies are
  feature-gated.
- Implement `ShardWriter` rotation by count and byte size.
- Support fixed `mtime`, mode, user, and group for reproducible output.

Done when Rust-written shards can be read by Python `webdataset`, and Python
writer test equivalents pass for bytes, text, JSON, gzip fields, and shard
rotation.

### Phase 4: Cache and I/O Backends

- Implement `StreamingOpen` and `FileCache`.
- Implement `url_to_cache_name` parity for common schemes.
- Implement atomic download to temp file then rename.
- Implement LRU cleanup by size with injectable clock/filesystem hooks for
  tests.
- Add native HTTP backend behind a feature.
- Consider command-backed `pipe:` and cloud tools only behind explicit features
  and runtime opt-in.
- Keep secure mode as a configuration object, not a global.

Done when cache, local file, HTTP, and security tests cover the same decision
points as Python without requiring external CLI tools by default.

### Phase 5: Decoders and Binary Formats

- Implement basic decoders:
  - `txt`, `text`, `transcript` -> UTF-8;
  - `cls`, `cls2`, `index`, `inx`, `id` -> integer;
  - `json`, `jsn` -> JSON;
  - `.gz` pre-decoding with continuation.
- Implement image decoding behind `image`.
- Implement TenBin encode/decode with compatibility tests against Python.
- Add optional MsgPack, CBOR, NPY/NPZ support.
- Do not implement unsafe pickle or PyTorch deserialization in core. Put those
  behind Python bindings or explicit compatibility modules with warnings.

Done when decoder parity covers text, int, JSON, gzip text, image dimensions,
and TenBin round trips.

### Phase 6: Advanced Shards and Interop

- Implement `ResampledShards` with deterministic and nondeterministic modes.
- Implement YAML `MultiShardSample` if still useful, but mark it compatibility
  oriented because Python considers it obsolete.
- Implement `DirectoryShardList` with explicit platform handling.
- Add optional CLI for inspection, conversion, validation, and shard creation.
- Add optional PyO3 package if Python users should be able to swap in Rust for
  core reading/writing.

Done when advanced shard-list tests pass or are intentionally documented as
unsupported.

## Compatibility Strategy

Use three layers of tests:

- Golden tests against existing files in `../webdataset/testdata`.
- Cross-language tests that write in Rust and read in Python, then write in
  Python and read in Rust.
- Property tests for grouping, brace expansion, cache-name normalization, and
  TenBin chunk padding.

Suggested early commands:

```powershell
cargo fmt --all
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
.\..\.venv\Scripts\python.exe -m pytest ..\webdataset\tests\test_writer.py -q
```

The Python pytest command should later be replaced by targeted cross-language
tests that generate temporary shards.

## Deliberate Differences From Python

- Prefer typed builders and explicit configuration over global environment
  mutation.
- Treat shell pipes and URL rewrites as unsafe capabilities requiring explicit
  opt-in.
- Keep core APIs byte-oriented; decoded values are optional layers.
- Use native Rust I/O where practical instead of shelling out to `curl`,
  `gsutil`, or `ais` by default.
- Return typed errors instead of handler callbacks that mutate exceptions.
- Avoid PyTorch-specific behavior in core; expose worker/node splitting as
  explicit parameters.

## QA

- Should the first release target Rust-only users, Python acceleration through
  PyO3, or both?
    Both
- Is native HTTP required in the MVP, or is local-file reading enough first?
    No
- Which decoded tensor representation should be canonical: `ndarray`, a custom
  tensor view, or raw bytes plus format metadata?
    raw bytes plus format metadata
- How strict should Python parity be for legacy features such as pipe URLs,
  pickle, torch `.pth`, LMDB cache, and obsolete YAML shard specs?
    Drop
