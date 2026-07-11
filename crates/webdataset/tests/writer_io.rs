mod common;

use std::fs;
use std::fs::File;
use std::io::{self, Cursor, Write};
use std::path::{Path, PathBuf};

use webdataset::{
    Compression, Error, Result, ShardWriter, Suffix, TarWriter, UrlSpec, WriteSample, read_samples,
    read_samples_from_reader,
};

#[derive(Debug, Default)]
struct FlushFailWriter {
    bytes: Vec<u8>,
}

impl Write for FlushFailWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("synthetic flush failure"))
    }
}

#[test]
fn boxed_tar_writer_round_trips_local_path() -> Result<()> {
    let path = common::temp_path("webdataset-rs-boxed-writer", "tar");
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "boxed writer")?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build_boxed()?;
    writer.write(&sample)?;
    writer.finish()?;

    let samples = read_samples(path.to_string_lossy())?;
    let text = Suffix::new("txt")?;

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "sample");
    assert_eq!(samples[0].field(&text), Some(&b"boxed writer"[..]));

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[test]
fn injected_writer_preserves_builder_options_and_bytes() -> Result<()> {
    let path = common::temp_path("webdataset-rs-injected-writer", "tar");
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "injected writer")?;

    let mut file_writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .keep_meta(true)
        .mode(0o640)
        .user("alice")
        .group("dataset")
        .mtime(123)
        .build()?;
    file_writer.write(&sample)?;
    file_writer.finish()?;
    drop(file_writer);

    let mut injected_writer = TarWriter::builder("unused.tar")
        .compression(Compression::None)
        .keep_meta(true)
        .mode(0o640)
        .user("alice")
        .group("dataset")
        .mtime(123)
        .build_from_writer(Vec::new())?;
    injected_writer.write(&sample)?;
    let injected = injected_writer.into_inner()?;
    let file_bytes = fs::read(&path).expect("read path-based tar");

    assert_eq!(injected, file_bytes);

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[test]
fn into_inner_finishes_tar_without_an_explicit_finish() -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "direct extraction")?;
    let mut writer = TarWriter::builder("unused.tar")
        .compression(Compression::None)
        .mtime(0)
        .build_from_writer(Vec::new())?;
    writer.write(&sample)?;

    let bytes = writer.into_inner()?;
    let samples = read_samples_from_reader(Cursor::new(bytes), "memory.tar")?;
    let text = Suffix::new("txt")?;

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].field(&text), Some(&b"direct extraction"[..]));
    Ok(())
}

#[test]
fn into_inner_after_finish_does_not_change_the_tar_stream() -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "finished extraction")?;
    let builder = || {
        TarWriter::builder("unused.tar")
            .compression(Compression::None)
            .mtime(0)
            .build_from_writer(Vec::new())
    };

    let mut direct = builder()?;
    direct.write(&sample)?;
    let direct = direct.into_inner()?;

    let mut explicitly_finished = builder()?;
    explicitly_finished.write(&sample)?;
    explicitly_finished.finish()?;
    let explicitly_finished = explicitly_finished.into_inner()?;

    assert_eq!(explicitly_finished, direct);
    Ok(())
}

#[test]
fn into_inner_returns_flush_failures() -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "flush failure")?;
    let mut writer = TarWriter::from_writer(FlushFailWriter::default());
    writer.write(&sample)?;

    let error = writer
        .into_inner()
        .expect_err("extracting the failing writer must report its flush error");

    assert!(error.to_string().contains("synthetic flush failure"));
    Ok(())
}

#[cfg(feature = "gzip")]
#[test]
fn injected_writer_into_inner_finishes_compression() -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "compressed extraction")?;
    let builder = || TarWriter::builder("unused.tar.gz").build_from_writer(Vec::new());

    let mut direct = builder()?;
    direct.write(&sample)?;
    let direct = direct.into_inner()?;

    let mut explicitly_finished = builder()?;
    explicitly_finished.write(&sample)?;
    explicitly_finished.finish()?;
    let explicitly_finished = explicitly_finished.into_inner()?;

    let samples = read_samples_from_reader(Cursor::new(&direct), "memory.tar.gz")?;
    let text = Suffix::new("txt")?;

    assert_eq!(explicitly_finished, direct);
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].field(&text), Some(&b"compressed extraction"[..]));
    Ok(())
}

#[cfg(feature = "gzip")]
#[test]
fn compressed_into_inner_returns_underlying_flush_failures() -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "compressed flush failure")?;
    let mut writer =
        TarWriter::builder("unused.tar.gz").build_from_writer(FlushFailWriter::default())?;
    writer.write(&sample)?;

    let error = writer
        .into_inner()
        .expect_err("extracting the compressed writer must report its flush error");

    assert!(error.to_string().contains("synthetic flush failure"));
    Ok(())
}

#[test]
fn dash_is_read_or_write_stdio_by_context() {
    assert!(matches!(UrlSpec::parse("-"), UrlSpec::Stdin));
    assert!(matches!(UrlSpec::parse_output("-"), UrlSpec::Stdout));
}

#[test]
fn tar_writer_sorts_entries_and_skips_metadata_by_default() -> Result<()> {
    let path = common::temp_path("webdataset-rs-writer-entry-order", "tar");
    let mut sample = WriteSample::new("nested/sample")?;
    sample.insert("txt", "text")?;
    sample.insert("_meta", "ignored")?;
    sample.insert("cls", "1")?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let names = tar_headers(&path)?
        .into_iter()
        .map(|entry| entry.name)
        .collect::<Vec<_>>();

    assert_eq!(names, ["nested/sample.cls", "nested/sample.txt"]);
    assert_eq!(read_keys(&path)?, ["nested/sample"]);

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[test]
fn shard_writer_forwards_reproducible_tar_options() -> Result<()> {
    let root = temp_dir("webdataset-rs-shard-writer-options")?;
    let pattern = root.join("shard-%02d.tar").to_string_lossy().into_owned();
    let shard = root.join("shard-00.tar");
    let mut sample = WriteSample::new("sample")?;
    sample.insert("_meta", "kept")?;
    sample.insert("txt", "hello")?;

    let mut writer = ShardWriter::builder(pattern)
        .compression(Compression::None)
        .keep_meta(true)
        .mode(0o640)
        .user("alice")
        .group("dataset")
        .mtime(123)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let entries = tar_headers(&shard)?;
    let text = entries
        .iter()
        .find(|entry| entry.name == "sample.txt")
        .expect("text entry should be written");

    assert!(entries.iter().any(|entry| entry.name == "sample._meta"));
    assert_eq!(text.mode, 0o640);
    assert_eq!(text.mtime, 123);
    assert_eq!(text.user.as_deref(), Some("alice"));
    assert_eq!(text.group.as_deref(), Some("dataset"));

    fs::remove_dir_all(&root).expect("remove temp dir");
    Ok(())
}

#[test]
fn shard_writer_rotates_by_payload_size() -> Result<()> {
    let root = temp_dir("webdataset-rs-shard-writer-size")?;
    let pattern = root.join("shard-%02d.tar").to_string_lossy().into_owned();
    let first = root.join("shard-00.tar");
    let second = root.join("shard-01.tar");

    let mut writer = ShardWriter::builder(pattern)
        .compression(Compression::None)
        .maxsize(1)
        .mtime(0)
        .build()?;
    for key in ["first", "second"] {
        let mut sample = WriteSample::new(key)?;
        sample.insert("txt", "hello")?;
        writer.write(&sample)?;
    }
    writer.finish()?;

    assert_eq!(read_keys(&first)?, ["first"]);
    assert_eq!(read_keys(&second)?, ["second"]);

    fs::remove_dir_all(&root).expect("remove temp dir");
    Ok(())
}

#[derive(Debug)]
struct HeaderSummary {
    name: String,
    mode: u32,
    mtime: u64,
    user: Option<String>,
    group: Option<String>,
}

fn tar_headers(path: &Path) -> Result<Vec<HeaderSummary>> {
    let file = File::open(path).map_err(|source| Error::io("opening tar shard", source))?;
    let mut archive = tar::Archive::new(file);
    let entries = archive
        .entries()
        .map_err(|source| Error::io("opening tar entries", source))?;
    let mut headers = Vec::new();

    for entry in entries {
        let entry = entry.map_err(|source| Error::io("reading tar entry", source))?;
        let name = entry
            .path()
            .map_err(|source| Error::io("reading tar path", source))?
            .to_string_lossy()
            .into_owned();
        let header = entry.header();
        headers.push(HeaderSummary {
            name,
            mode: header
                .mode()
                .map_err(|source| Error::io("reading tar mode", source))?,
            mtime: header
                .mtime()
                .map_err(|source| Error::io("reading tar mtime", source))?,
            user: header
                .username()
                .expect("tar username should be UTF-8")
                .map(ToOwned::to_owned),
            group: header
                .groupname()
                .expect("tar group name should be UTF-8")
                .map(ToOwned::to_owned),
        });
    }

    Ok(headers)
}

fn read_keys(path: &Path) -> Result<Vec<String>> {
    Ok(read_samples(path.to_string_lossy())?
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect())
}

fn temp_dir(stem: &str) -> Result<PathBuf> {
    let dir = common::temp_path(stem, "dir");
    fs::create_dir_all(&dir).map_err(|source| Error::io("creating temp dir", source))?;
    Ok(dir)
}
