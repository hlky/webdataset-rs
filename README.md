# webdataset-rs

`webdataset-rs` is an idiomatic Rust implementation of the WebDataset shard
format and streaming data workflows.

The first milestone is a Rust library crate that reads and writes WebDataset
tar shards compatible with the Python `webdataset` package, plus a small CLI
for inspecting, validating, converting, and creating shards. The core API is
byte-oriented by default, with optional decoding and interop layers behind
additive feature flags.

## Example

```rust
use webdataset::{BasicDecoder, Result, WebDataset};

fn main() -> Result<()> {
    let dataset = WebDataset::builder("shards-{000000..000099}.tar")
        .shard_shuffle_seed(100, 17)
        .split_by_worker(0, 1)
        .decode(BasicDecoder::new())
        .build()?;

    for sample in dataset {
        let sample = sample?;
        println!("{}", sample.key());
    }

    Ok(())
}
```

## Workspace

```text
Cargo.toml
crates/
  webdataset-cli/
    Cargo.toml
    src/
  webdataset-py/
    Cargo.toml
    src/
  webdataset/
    Cargo.toml
    src/
```

The default feature set enables gzip support. Optional bzip2, xz, image, HTTP,
MsgPack, CBOR, NumPy NPY/NPZ, and `pipe:` command support are available behind
additive features; TenBin tensor encoding and decoding are part of the core
byte-oriented API. Pipe commands require both the `pipe-command` feature and an
explicit runtime opt-in such as `SecurityOptions::allow_pipe_commands` or the
CLI's `--allow-pipe` flag. URL rewrites from `GOPEN_REWRITE` and explicit
rewrite rules require `SecurityOptions::allow_url_rewrites` or the CLI's
`--allow-url-rewrite` flag.

## CLI

```powershell
cargo run -p webdataset-cli -- inspect --json shard.tar
cargo run -p webdataset-cli -- validate shard-000.tar shard-001.tar
cargo run -p webdataset-cli -- convert input.tar output.tgz --mtime 0
cargo run -p webdataset-cli -- create .\fields output.tar --mtime 0
cargo run -p webdataset-cli -- create .\fields - > output.tar
```

The `create` command expects files named like `key.suffix`, grouped by key into
WebDataset samples. Nested directories become path components in the sample key.

## Compatibility Notes

The core crate intentionally keeps samples byte-oriented and exposes optional
decoders as a layer on top. Shard metadata can be attached to `Shard` values by
advanced shard-list implementations, while legacy YAML `MultiShardSample`,
pickle, PyTorch `.pth`, and LMDB cache compatibility are intentionally outside
the first release scope.

## Python

`crates/webdataset-py` exposes a small PyO3 module named `webdataset_rs` for raw
sample reading and writing:

```python
import webdataset_rs as wds

for sample in wds.RawDataset("shards-{000000..000099}.tar"):
    print(sample["__key__"], sample["jpg"])

wds.write_samples("out.tar", [{"__key__": "a", "txt": b"hello"}], mtime=0)
```

Build it as an extension module with Maturin from `crates/webdataset-py`, or via
Cargo for local development:

```powershell
cargo build -p webdataset-py --features extension-module
```

## Fixtures

Tests reference the Python package checked out next to this Rust workspace:

```text
../webdataset/testdata
```

Those fixtures remain owned by the upstream Python project and retain their
original BSD-3-Clause license.

## Verification

```powershell
cargo fmt --all
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --no-default-features
cargo test --workspace --no-default-features
```
