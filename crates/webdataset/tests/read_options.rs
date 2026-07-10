mod common;

use std::fs;
use std::path::Path;

use webdataset::{
    Compression, Result, Shard, StreamingOpen, Suffix, TarReadOptions, TarWriter, WebDataset,
    WriteSample, read_samples, read_samples_from_opened_stream, read_samples_with_options,
    tarfile_samples_with_options,
};

#[test]
fn reader_skips_metadata_entries_by_default() -> Result<()> {
    let path = common::temp_path("webdataset-read-options-default", "tar");
    write_metadata_shard(&path)?;

    let samples = read_samples(path.to_string_lossy())?;

    assert_eq!(keys(&samples), ["sample"]);

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

#[test]
fn direct_reader_can_keep_metadata_entries() -> Result<()> {
    let path = common::temp_path("webdataset-read-options-direct", "tar");
    write_metadata_shard(&path)?;

    let samples = read_samples_with_options(
        path.to_string_lossy(),
        TarReadOptions::new().skip_meta(false),
    )?;
    let text = Suffix::new("txt")?;

    assert_eq!(keys(&samples), ["__metadata__/info", "sample"]);
    assert_eq!(samples[0].field(&text), Some(b"metadata".as_slice()));
    assert_eq!(samples[1].field(&text), Some(b"payload".as_slice()));

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

#[test]
fn pipeline_and_builder_can_keep_metadata_entries() -> Result<()> {
    let path = common::temp_path("webdataset-read-options-pipeline", "tar");
    write_metadata_shard(&path)?;
    let url = path.to_string_lossy().to_string();

    let shards = [Shard::new(url.clone())];
    let pipeline_samples =
        tarfile_samples_with_options(shards, TarReadOptions::new().skip_meta(false))
            .collect::<Result<Vec<_>>>()?;
    let builder_samples = WebDataset::builder(url)
        .skip_meta(false)
        .build()?
        .collect::<Result<Vec<_>>>()?;

    assert_eq!(keys(&pipeline_samples), ["__metadata__/info", "sample"]);
    assert_eq!(keys(&builder_samples), ["__metadata__/info", "sample"]);

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

#[test]
fn opened_stream_samples_preserve_source_metadata() -> Result<()> {
    let path = common::temp_path("webdataset-read-options-source", "tar");
    write_regular_shard(&path)?;
    let url = path.to_string_lossy().to_string();
    let opened = StreamingOpen::new().open(&url)?;

    let samples = read_samples_from_opened_stream(opened)?;

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].url(), url);
    assert_eq!(samples[0].local_path(), Some(path.as_path()));

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

fn write_metadata_shard(path: &Path) -> Result<()> {
    let mut metadata = WriteSample::new("__metadata__/info")?;
    metadata.insert("txt", "metadata")?;
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "payload")?;

    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&metadata)?;
    writer.write(&sample)?;
    writer.finish()
}

fn write_regular_shard(path: &Path) -> Result<()> {
    let mut sample = WriteSample::new("sample")?;
    sample.insert("txt", "payload")?;

    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()
}

fn keys(samples: &[webdataset::Sample]) -> Vec<String> {
    samples
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect()
}
