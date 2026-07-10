mod common;

use std::fs;
use std::fs::File;
use std::path::{Path, PathBuf};

use webdataset::{
    Compression, Error, Result, ShardWriter, Suffix, TarWriter, UrlSpec, WriteSample, read_samples,
};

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
