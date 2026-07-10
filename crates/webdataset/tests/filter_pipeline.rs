mod common;

use std::fs;

use webdataset::{
    Compression, Pipeline, RenameSpec, Result, SimpleShardList, Suffix, TarWriter, WriteSample,
    batched, extract_keys, map, read_samples, rename, rename_keys, repeat, select, split_by_worker,
    tarfile_samples, to_tuple, unbatched, with_epoch,
};

#[test]
fn pipeline_from_composes_public_filter_stages() -> Result<()> {
    let path = common::temp_path("webdataset-rs-filter-pipeline", "tar");
    write_text_samples(&path, [("drop", "skip me"), ("keep", "selected")])?;

    let samples = read_samples(path.to_string_lossy())?;
    let tuples = Pipeline::from(samples)
        .then(|samples| select(samples, |sample| sample.key().as_str() == "keep"))
        .then(|samples| to_tuple(samples, ["txt"]).expect("valid tuple spec"))
        .collect::<Result<Vec<_>>>()?;

    assert_eq!(tuples, [vec![b"selected".to_vec()]]);

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[test]
fn pipeline_from_shard_list_composes_reader_stages() -> Result<()> {
    let drop_path = common::temp_path("webdataset-rs-filter-pipeline-drop", "tar");
    let keep_path = common::temp_path("webdataset-rs-filter-pipeline-keep", "tar");
    write_text_samples(&drop_path, [("drop", "skip me")])?;
    write_text_samples(&keep_path, [("keep", "selected")])?;
    let urls = [drop_path.to_string_lossy(), keep_path.to_string_lossy()]
        .into_iter()
        .map(|path| path.to_string())
        .collect::<Vec<_>>();

    let samples = Pipeline::from(SimpleShardList::new(urls)?)
        .then(|shards| split_by_worker(shards, 1, 2).expect("valid worker split"))
        .then(tarfile_samples)
        .collect::<Result<Vec<_>>>()?;
    let text = Suffix::new("txt")?;

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "keep");
    assert_eq!(samples[0].field(&text), Some(b"selected".as_slice()));

    fs::remove_file(&drop_path).expect("remove temp tar");
    fs::remove_file(&keep_path).expect("remove temp tar");
    Ok(())
}

#[test]
fn pipeline_composes_epoch_batch_and_map_stages() {
    let values = Pipeline::from([1, 2])
        .then(|items| repeat(items, 2))
        .then(|items| with_epoch(items, 5))
        .then(|items| map(items, |value| value * 10))
        .then(|items| batched(items, 2, true).expect("valid batch size"))
        .then(unbatched)
        .collect::<Vec<_>>();

    assert_eq!(values, [10, 20, 10, 20, 10]);
}

#[test]
fn field_transforms_support_renaming_globs_and_extraction() -> Result<()> {
    let path = common::temp_path("webdataset-rs-filter-fields", "tar");
    write_labeled_samples(&path, [("first", "alpha", "1"), ("second", "beta", "2")])?;

    let samples = read_samples(path.to_string_lossy())?;
    let renamed =
        rename(samples, [RenameSpec::new("body", "txt")?], true).collect::<Result<Vec<_>>>()?;
    let renamed =
        rename_keys(renamed, [("label", "cls")], true, true, true).collect::<Result<Vec<_>>>()?;
    let rows = extract_keys(renamed, ["bo*", ".label"], true, false).collect::<Result<Vec<_>>>()?;

    assert_eq!(
        rows,
        [
            vec![b"alpha".to_vec(), b"1".to_vec()],
            vec![b"beta".to_vec(), b"2".to_vec()]
        ]
    );

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

fn write_text_samples(
    path: &std::path::Path,
    samples: impl IntoIterator<Item = (&'static str, &'static str)>,
) -> Result<()> {
    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    for (key, text) in samples {
        let mut sample = WriteSample::new(key)?;
        sample.insert("txt", text)?;
        writer.write(&sample)?;
    }
    writer.finish()
}

fn write_labeled_samples(
    path: &std::path::Path,
    samples: impl IntoIterator<Item = (&'static str, &'static str, &'static str)>,
) -> Result<()> {
    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    for (key, text, class) in samples {
        let mut sample = WriteSample::new(key)?;
        sample.insert("txt", text)?;
        sample.insert("cls", class)?;
        writer.write(&sample)?;
    }
    writer.finish()
}
