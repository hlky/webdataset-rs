mod common;

use std::fs;
#[cfg(feature = "http")]
use std::io::{Read as _, Write as _};
#[cfg(feature = "http")]
use std::net::TcpListener;
use std::path::{Path, PathBuf};
#[cfg(feature = "http")]
use std::thread;

use webdataset::{
    BasicDecoder, Compression, Result, Shard, Suffix, TarWriter, Value, WebDataset, WriteSample,
    split_by_node, split_by_worker, tarfile_samples,
};
#[cfg(feature = "http")]
use webdataset::{FileCache, tarfile_samples_with_cache};

#[test]
fn split_by_worker_partitions_shards_by_index() -> Result<()> {
    let shards = (0..6)
        .map(|index| Shard::new(format!("shard-{index}.tar")))
        .collect::<Vec<_>>();

    let selected = split_by_worker(shards, 1, 3)?
        .map(|shard| shard.url().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(selected, ["shard-1.tar", "shard-4.tar"]);

    Ok(())
}

#[test]
fn split_by_worker_rejects_invalid_groups() {
    let zero_workers =
        split_by_worker(Vec::<Shard>::new(), 0, 0).expect_err("zero workers should be invalid");
    let out_of_range = split_by_worker(Vec::<Shard>::new(), 2, 2)
        .expect_err("worker id outside group should be invalid");

    assert!(zero_workers.to_string().contains("greater than zero"));
    assert!(out_of_range.to_string().contains("worker id"));
}

#[test]
fn split_by_node_partitions_shards_by_index() -> Result<()> {
    let shards = (0..8)
        .map(|index| Shard::new(format!("shard-{index}.tar")))
        .collect::<Vec<_>>();

    let selected = split_by_node(shards, 2, 4)?
        .map(|shard| shard.url().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(selected, ["shard-2.tar", "shard-6.tar"]);

    Ok(())
}

#[test]
fn split_by_node_rejects_invalid_groups() {
    let zero_nodes =
        split_by_node(Vec::<Shard>::new(), 0, 0).expect_err("zero nodes should be invalid");
    let out_of_range = split_by_node(Vec::<Shard>::new(), 2, 2)
        .expect_err("node id outside group should be invalid");

    assert!(zero_nodes.to_string().contains("greater than zero"));
    assert!(out_of_range.to_string().contains("node id"));
}

#[test]
fn tarfile_samples_reads_multiple_shards() -> Result<()> {
    let paths = write_numbered_shards("tarfile-samples", 4)?;
    let shards = paths
        .iter()
        .map(|path| Shard::new(path.to_string_lossy()))
        .collect::<Vec<_>>();

    let samples = tarfile_samples(shards).collect::<Result<Vec<_>>>()?;
    let keys = samples
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(keys, ["sample-0", "sample-1", "sample-2", "sample-3"]);

    remove_files(&paths);
    Ok(())
}

#[test]
fn webdataset_builder_reads_split_shards() -> Result<()> {
    let paths = write_numbered_shards("webdataset-split", 4)?;
    let urls = paths
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect::<Vec<_>>();

    let samples = WebDataset::from_urls(urls)
        .split_by_worker(1, 2)
        .build()?
        .collect::<Result<Vec<_>>>()?;
    let keys = samples
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(keys, ["sample-1", "sample-3"]);

    remove_files(&paths);
    Ok(())
}

#[test]
fn webdataset_builder_composes_node_and_worker_splits() -> Result<()> {
    let paths = write_numbered_shards("webdataset-node-worker-split", 8)?;
    let urls = paths
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect::<Vec<_>>();

    let samples = WebDataset::from_urls(urls)
        .split_by_node(1, 2)
        .split_by_worker(1, 2)
        .build()?
        .collect::<Result<Vec<_>>>()?;
    let keys = samples
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(keys, ["sample-3", "sample-7"]);

    remove_files(&paths);
    Ok(())
}

#[test]
fn webdataset_builder_shard_shuffle_is_seeded() -> Result<()> {
    let paths = write_numbered_shards("webdataset-shuffle", 6)?;
    let urls = paths
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect::<Vec<_>>();
    let expected = (0..6)
        .map(|index| format!("sample-{index}"))
        .collect::<Vec<_>>();

    let first = shuffled_keys(urls.clone(), 17)?;
    let second = shuffled_keys(urls, 17)?;
    let mut sorted = first.clone();
    sorted.sort();

    assert_eq!(first, second);
    assert_eq!(sorted, expected);

    remove_files(&paths);
    Ok(())
}

#[test]
fn webdataset_builder_rejects_invalid_shard_shuffle() {
    let error = WebDataset::from_urls(["unused.tar"])
        .shard_shuffle(0)
        .build()
        .expect_err("zero shuffle buffer should be invalid");

    assert!(error.to_string().contains("greater than zero"));
}

#[test]
fn webdataset_builder_decodes_samples() -> Result<()> {
    let path = common::temp_path("webdataset-decode", "tar");
    write_shard(&path, "sample-10", 10)?;

    let decoded = WebDataset::builder(path.to_string_lossy())
        .decode(BasicDecoder::new())
        .build()?
        .collect::<Result<Vec<_>>>()?;
    let text = Suffix::new("txt")?;
    let class = Suffix::new("cls")?;

    assert_eq!(
        decoded[0].field(&text),
        Some(&Value::Text("sample sample-10".to_owned()))
    );
    assert_eq!(decoded[0].field(&class), Some(&Value::Int(10)));

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[cfg(feature = "http")]
#[test]
fn webdataset_builder_streams_http_shard_without_cache() -> Result<()> {
    let source = common::temp_path("webdataset-http-stream-source", "tar");
    write_shard(&source, "streamed-sample", 11)?;
    let payload =
        fs::read(&source).map_err(|source| webdataset::Error::io("reading tar", source))?;
    let (url, handle) = serve_once(payload);

    let samples = WebDataset::from_urls([url.clone()])
        .build()?
        .collect::<Result<Vec<_>>>()?;
    let text = Suffix::new("txt")?;
    let class = Suffix::new("cls")?;

    handle.join().expect("server thread");
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "streamed-sample");
    assert_eq!(samples[0].url(), url);
    assert!(samples[0].local_path().is_none());
    assert_eq!(
        samples[0].field(&text),
        Some(b"sample streamed-sample".as_slice())
    );
    assert_eq!(samples[0].field(&class), Some(b"11".as_slice()));

    fs::remove_file(&source).expect("remove source tar");
    Ok(())
}

#[cfg(feature = "http")]
#[test]
fn tarfile_samples_with_cache_reads_http_shard() -> Result<()> {
    let source = common::temp_path("webdataset-cache-source", "tar");
    write_shard(&source, "cached-sample", 5)?;
    let payload =
        fs::read(&source).map_err(|source| webdataset::Error::io("reading tar", source))?;
    let (url, handle) = serve_once(payload);
    let cache_dir = common::temp_path("webdataset-cache", "dir");
    fs::create_dir_all(&cache_dir)
        .map_err(|source| webdataset::Error::io("creating cache dir", source))?;
    let cache = FileCache::builder(&cache_dir)
        .cleanup_interval(None)
        .build();

    let samples =
        tarfile_samples_with_cache([Shard::new(url)], cache).collect::<Result<Vec<_>>>()?;
    let cached_path = samples[0]
        .local_path()
        .expect("cached sample should carry a local path")
        .to_path_buf();
    let text = Suffix::new("txt")?;
    let class = Suffix::new("cls")?;

    handle.join().expect("server thread");
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "cached-sample");
    assert_eq!(
        samples[0].field(&text),
        Some(b"sample cached-sample".as_slice())
    );
    assert_eq!(samples[0].field(&class), Some(b"5".as_slice()));
    assert!(cached_path.starts_with(&cache_dir));
    assert!(cached_path.is_file());

    fs::remove_file(&source).expect("remove source tar");
    fs::remove_dir_all(&cache_dir).expect("remove cache dir");
    Ok(())
}

#[cfg(feature = "http")]
#[test]
fn webdataset_builder_decodes_http_shard_through_cache() -> Result<()> {
    let source = common::temp_path("webdataset-builder-cache-source", "tar");
    write_shard(&source, "builder-cached-sample", 8)?;
    let payload =
        fs::read(&source).map_err(|source| webdataset::Error::io("reading tar", source))?;
    let (url, handle) = serve_once(payload);
    let cache_dir = common::temp_path("webdataset-builder-cache", "dir");
    fs::create_dir_all(&cache_dir)
        .map_err(|source| webdataset::Error::io("creating cache dir", source))?;
    let cache = FileCache::builder(&cache_dir)
        .cleanup_interval(None)
        .build();

    let decoded = WebDataset::from_urls([url])
        .decode(BasicDecoder::new())
        .build_with_cache(cache)?
        .collect::<Result<Vec<_>>>()?;
    let text = Suffix::new("txt")?;
    let class = Suffix::new("cls")?;

    handle.join().expect("server thread");
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].key().as_str(), "builder-cached-sample");
    assert!(decoded[0].local_path().is_some());
    assert_eq!(
        decoded[0].field(&text),
        Some(&Value::Text("sample builder-cached-sample".to_owned()))
    );
    assert_eq!(decoded[0].field(&class), Some(&Value::Int(8)));

    fs::remove_file(&source).expect("remove source tar");
    fs::remove_dir_all(&cache_dir).expect("remove cache dir");
    Ok(())
}

fn write_numbered_shards(stem: &str, count: usize) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for index in 0..count {
        let path = common::temp_path(&format!("{stem}-{index}"), "tar");
        write_shard(&path, &format!("sample-{index}"), index)?;
        paths.push(path);
    }
    Ok(paths)
}

fn write_shard(path: &Path, key: &str, class: usize) -> Result<()> {
    let mut sample = WriteSample::new(key)?;
    sample.insert("txt", format!("sample {key}"))?;
    sample.insert("cls", class.to_string())?;

    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()
}

fn shuffled_keys(urls: Vec<String>, seed: u64) -> Result<Vec<String>> {
    Ok(WebDataset::from_urls(urls)
        .shard_shuffle_seed(6, seed)
        .build()?
        .collect::<Result<Vec<_>>>()?
        .iter()
        .map(|sample| sample.key().as_str().to_owned())
        .collect())
}

fn remove_files(paths: &[PathBuf]) {
    for path in paths {
        fs::remove_file(path).expect("remove temp tar");
    }
}

#[cfg(feature = "http")]
fn serve_once(payload: Vec<u8>) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
    let address = listener.local_addr().expect("server address");
    let url = format!("http://{address}/sample.tar");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept connection");
        let mut request = [0u8; 1024];
        let _ = stream.read(&mut request).expect("read request");
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream.write_all(header.as_bytes()).expect("write header");
        stream.write_all(&payload).expect("write payload");
    });
    (url, handle)
}
