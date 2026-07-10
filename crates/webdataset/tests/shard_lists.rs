mod common;

use std::fs;
use std::path::{Path, PathBuf};

use webdataset::{
    DirectoryMode, DirectorySelect, DirectoryShardList, ResampledShards, Result, Shard,
    ShardMetadata,
};

#[test]
fn shard_metadata_is_explicit_and_mutable() {
    let metadata = ShardMetadata::from_pairs([("split", "train"), ("source", "manifest")]);
    let mut shard = Shard::with_metadata("train-000.tar", metadata);

    assert_eq!(shard.url(), "train-000.tar");
    assert_eq!(shard.local_path(), None);
    assert_eq!(shard.metadata_value("split"), Some("train"));
    assert_eq!(shard.metadata().len(), 2);

    let previous = shard.set_metadata("split", "validation");

    assert_eq!(previous.as_deref(), Some("train"));
    assert_eq!(shard.metadata_value("split"), Some("validation"));
    assert_eq!(
        shard.metadata().iter().collect::<Vec<_>>(),
        [("source", "manifest"), ("split", "validation")]
    );
}

#[test]
fn shard_can_carry_local_path_and_metadata() {
    let shard = Shard::with_local_path_and_metadata(
        "cache://train-000.tar",
        "cache/train-000.tar",
        ShardMetadata::from_pairs([("weight", "2.0")]),
    )
    .with_metadata_value("split", "train");

    assert_eq!(shard.url(), "cache://train-000.tar");
    assert_eq!(
        shard
            .local_path()
            .expect("local path should be present")
            .to_string_lossy(),
        "cache/train-000.tar"
    );
    assert_eq!(shard.metadata_value("weight"), Some("2.0"));
    assert_eq!(shard.metadata_value("split"), Some("train"));
}

#[test]
fn deterministic_resampling_is_epoch_based() -> Result<()> {
    let urls = ["a.tar", "b.tar", "c.tar"];
    let mut first = ResampledShards::builder(urls)
        .nshards(32)
        .seed(17)
        .deterministic(true)
        .build()?;
    let mut second = ResampledShards::builder(urls)
        .nshards(32)
        .seed(17)
        .deterministic(true)
        .build()?;

    let first_epoch = collect_epoch(&mut first);
    let second_first_epoch = collect_epoch(&mut second);
    let next_epoch = collect_epoch(&mut first);

    assert_eq!(first_epoch, second_first_epoch);
    assert_ne!(first_epoch, next_epoch);
    assert_eq!(first_epoch.len(), 32);
    assert_eq!(first.epoch(), 2);

    Ok(())
}

#[test]
fn default_resampling_draws_nondeterministic_epochs_from_urls() -> Result<()> {
    let urls = ["a.tar", "b.tar", "c.tar"];
    let mut shards = ResampledShards::builder(urls).nshards(64).build()?;

    let first_epoch = collect_epoch(&mut shards);
    let second_epoch = collect_epoch(&mut shards);

    assert!(!shards.is_deterministic());
    assert_eq!(first_epoch.len(), 64);
    assert_eq!(second_epoch.len(), 64);
    assert_eq!(shards.epoch(), 2);
    assert!(first_epoch.iter().all(|url| urls.contains(&url.as_str())));
    assert!(second_epoch.iter().all(|url| urls.contains(&url.as_str())));

    Ok(())
}

#[test]
fn resampling_rejects_empty_lists_by_default() {
    let error = ResampledShards::builder(Vec::<String>::new())
        .build()
        .expect_err("empty shard list should fail");

    assert!(error.to_string().contains("must not be empty"));
}

#[test]
fn resampling_can_iterate_empty_lists_when_requested() -> Result<()> {
    let mut shards = ResampledShards::builder(Vec::<String>::new())
        .nshards(4)
        .empty_check(false)
        .build()?;

    assert_eq!(collect_epoch(&mut shards), Vec::<String>::new());
    assert_eq!(shards.epoch(), 1);

    Ok(())
}

#[test]
fn directory_shard_list_keeps_completed_active_file() -> Result<()> {
    let dir = temp_dir("directory-keep")?;
    let original = dir.join("first.tar");
    write_file(&original, b"first")?;

    let mut shards = DirectoryShardList::builder(&dir)
        .pattern("*.tar")
        .mode(DirectoryMode::Keep)
        .select(DirectorySelect::Oldest)
        .build()?;
    let lease = shards
        .next_shard()?
        .expect("directory should contain one shard");
    let active = lease.active_path().to_path_buf();
    let active_name = active
        .file_name()
        .and_then(|name| name.to_str())
        .expect("active file name should be UTF-8")
        .to_owned();

    assert_eq!(lease.original_path(), original.as_path());
    assert!(active_name.ends_with(&format!("._{}_", std::process::id())));
    assert!(!original.exists());
    assert!(active.exists());

    lease.finish()?;

    assert!(!active.exists());
    assert!(dir.join("first.tar._done_").exists());

    fs::remove_dir_all(&dir).expect("remove temp dir");
    Ok(())
}

#[test]
fn directory_shard_list_unlinks_completed_active_file() -> Result<()> {
    let dir = temp_dir("directory-unlink")?;
    let original = dir.join("first.tar");
    write_file(&original, b"first")?;

    let mut shards = DirectoryShardList::builder(&dir)
        .pattern("*.tar")
        .mode(DirectoryMode::Unlink)
        .select(DirectorySelect::Oldest)
        .build()?;
    let lease = shards
        .next_shard()?
        .expect("directory should contain one shard");
    let active = lease.active_path().to_path_buf();

    lease.finish()?;

    assert!(!active.exists());
    assert!(!original.exists());

    fs::remove_dir_all(&dir).expect("remove temp dir");
    Ok(())
}

#[test]
fn directory_shard_list_resamples_completed_active_file() -> Result<()> {
    let dir = temp_dir("directory-resample")?;
    let original = dir.join("first.tar");
    write_file(&original, b"first")?;

    let mut shards = DirectoryShardList::builder(&dir)
        .pattern("*.tar")
        .mode(DirectoryMode::Resample)
        .select(DirectorySelect::Oldest)
        .build()?;
    let lease = shards
        .next_shard()?
        .expect("directory should contain one shard");
    let active = lease.active_path().to_path_buf();

    lease.finish()?;

    assert!(!active.exists());
    assert!(original.exists());

    fs::remove_dir_all(&dir).expect("remove temp dir");
    Ok(())
}

#[test]
fn directory_shard_list_matches_tar_like_default_pattern() -> Result<()> {
    let dir = temp_dir("directory-pattern")?;
    write_file(&dir.join("a.tar"), b"a")?;
    write_file(&dir.join("b.tgz"), b"b")?;
    write_file(&dir.join("c.tar.tgz"), b"c")?;
    write_file(&dir.join("d.zip"), b"d")?;

    let mut shards = DirectoryShardList::builder(&dir)
        .mode(DirectoryMode::Keep)
        .select(DirectorySelect::Oldest)
        .build()?;
    let mut originals = Vec::new();
    for _ in 0..3 {
        let lease = shards
            .next_shard()?
            .expect("tar-like candidate should be present");
        let name = lease
            .original_path()
            .file_name()
            .and_then(|name| name.to_str())
            .expect("candidate name should be UTF-8")
            .to_owned();
        originals.push(name);
        lease.finish()?;
    }
    originals.sort();

    assert_eq!(originals, ["a.tar", "b.tgz", "c.tar.tgz"]);
    assert!(shards.next_shard()?.is_none());
    assert!(dir.join("d.zip").exists());

    fs::remove_dir_all(&dir).expect("remove temp dir");
    Ok(())
}

fn collect_epoch(shards: &mut ResampledShards) -> Vec<String> {
    shards
        .iter_epoch()
        .map(|shard| shard.url().to_owned())
        .collect()
}

fn temp_dir(name: &str) -> Result<PathBuf> {
    let dir = common::temp_path(name, "dir");
    fs::create_dir_all(&dir)
        .map_err(|source| webdataset::Error::io("creating temp dir", source))?;
    Ok(dir)
}

fn write_file(path: &Path, contents: &[u8]) -> Result<()> {
    fs::write(path, contents).map_err(|source| webdataset::Error::io("writing temp file", source))
}
