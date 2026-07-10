#![cfg(feature = "gzip")]

mod common;

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::json;
use webdataset::{
    BasicDecoder, Compression, Suffix, TarWriter, Value, WebDataset, WriteSample, read_samples,
};

#[test]
fn python_reads_rust_written_tar() {
    let path = common::temp_path("webdataset-rs-python-read", "tar");
    let mut sample = WriteSample::new("a").expect("valid key");
    sample.insert("txt", "hello").expect("valid text field");
    sample.insert("cls", "3").expect("valid class field");
    sample
        .insert("json", json!({"a": 1}))
        .expect("valid JSON field");
    sample
        .insert("txt.gz", "hello gzip\n")
        .expect("valid gzip text field");

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()
        .expect("writer opens");
    writer.write(&sample).expect("sample writes");
    writer.finish().expect("writer finishes");

    let script = format!(
        r#"
import sys
sys.path.insert(0, r"{python_src}")
import webdataset as wds

samples = list(wds.DataPipeline(
    wds.SimpleShardList(r"{tar_url}"),
    wds.tarfile_samples,
    wds.decode(),
))
assert len(samples) == 1, len(samples)
sample = samples[0]
assert sample["txt"] == "hello", sample
assert sample["cls"] == 3, sample
assert sample["json"] == {{"a": 1}}, sample
assert sample["txt.gz"] == "hello gzip\n", sample
print("ok")
"#,
        python_src = common::python_src_path()
            .to_string_lossy()
            .replace('\\', "/"),
        tar_url = common::file_url(&path),
    );

    run_python(&script);

    fs::remove_file(&path).expect("remove temp tar");
}

#[test]
fn rust_reads_python_written_tar() {
    let path = common::temp_path("webdataset-rs-rust-read-python", "tar");
    let script = format!(
        r#"
import sys
sys.path.insert(0, r"{python_src}")
from webdataset import writer

with open(r"{output}", "wb") as stream:
    with writer.TarWriter(stream, compress=False, mtime=0) as sink:
        sink.write({{
            "__key__": "nested/a",
            "txt": "hello from python",
            "cls": 17,
            "json": {{"ok": True, "items": [1, 2, 3]}},
            "txt.gz": "compressed from python\n",
        }})
"#,
        python_src = common::python_src_path()
            .to_string_lossy()
            .replace('\\', "/"),
        output = path.to_string_lossy().replace('\\', "/"),
    );

    run_python(&script);

    let samples = read_samples(path.to_string_lossy()).expect("Rust should read Python tar");
    let raw = samples.first().expect("Python should write one sample");
    let decoded = BasicDecoder::new()
        .decode_sample(raw)
        .expect("Rust should decode Python writer fields");
    let text = Suffix::new("txt").expect("valid suffix");
    let class = Suffix::new("cls").expect("valid suffix");
    let json = Suffix::new("json").expect("valid suffix");
    let gzip_text = Suffix::new("txt.gz").expect("valid suffix");

    assert_eq!(samples.len(), 1);
    assert_eq!(raw.key().as_str(), "nested/a");
    assert_eq!(
        raw.suffixes().map(ToString::to_string).collect::<Vec<_>>(),
        ["cls", "json", "txt", "txt.gz"]
    );
    assert_eq!(
        decoded.field(&text),
        Some(&Value::Text("hello from python".to_owned()))
    );
    assert_eq!(decoded.field(&class), Some(&Value::Int(17)));
    assert!(matches!(
        decoded.field(&json),
        Some(Value::Json(value)) if value["ok"] == true && value["items"] == json!([1, 2, 3])
    ));
    assert_eq!(
        decoded.field(&gzip_text),
        Some(&Value::Text("compressed from python\n".to_owned()))
    );

    fs::remove_file(&path).expect("remove temp tar");
}

#[test]
fn rust_reads_python_shardwriter_rotation() {
    let dir = common::temp_path("webdataset-rs-python-shardwriter", "dir");
    fs::create_dir_all(&dir).expect("create temp shard directory");
    let pattern = dir.join("shard-%04d.tar");
    let script = format!(
        r#"
import sys
sys.path.insert(0, r"{python_src}")
from webdataset import writer

with writer.ShardWriter(
    r"{pattern}",
    maxcount=2,
    maxsize=10**9,
    verbose=0,
    opener=lambda name: open(name, "wb"),
    mtime=0,
) as sink:
    for index in range(5):
        sink.write({{
            "__key__": f"sample-{{index}}",
            "txt": f"text {{index}}",
            "cls": index,
        }})
"#,
        python_src = common::python_src_path()
            .to_string_lossy()
            .replace('\\', "/"),
        pattern = pattern.to_string_lossy().replace('\\', "/"),
    );

    run_python(&script);

    let paths = (0..3)
        .map(|index| dir.join(format!("shard-{index:04}.tar")))
        .collect::<Vec<_>>();
    for path in &paths {
        assert!(
            path.exists(),
            "expected Python ShardWriter to create {}",
            path.display()
        );
    }

    let urls = paths
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect::<Vec<_>>();
    let expected_urls = [
        urls[0].clone(),
        urls[0].clone(),
        urls[1].clone(),
        urls[1].clone(),
        urls[2].clone(),
    ];
    let samples = WebDataset::from_urls(urls)
        .decode(BasicDecoder::new())
        .build()
        .expect("Rust should build decoded dataset for Python shards")
        .collect::<webdataset::Result<Vec<_>>>()
        .expect("Rust should read Python ShardWriter output");
    let text = Suffix::new("txt").expect("valid suffix");
    let class = Suffix::new("cls").expect("valid suffix");
    let observed_urls = samples
        .iter()
        .map(|sample| sample.url().to_owned())
        .collect::<Vec<_>>();

    assert_eq!(samples.len(), 5);
    assert_eq!(observed_urls, expected_urls);
    for ((index, sample), expected_class) in samples.iter().enumerate().zip([0_i64, 1, 2, 3, 4]) {
        assert_eq!(sample.key().as_str(), format!("sample-{index}"));
        assert_eq!(
            sample.field(&text),
            Some(&Value::Text(format!("text {index}")))
        );
        assert_eq!(sample.field(&class), Some(&Value::Int(expected_class)));
    }

    fs::remove_dir_all(&dir).expect("remove temp shard directory");
}

fn run_python(script: &str) {
    let mut child = Command::new(common::python_exe())
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("python should start");
    child
        .stdin
        .as_mut()
        .expect("python stdin should be piped")
        .write_all(script.as_bytes())
        .expect("script should be written");
    let output = child.wait_with_output().expect("python should exit");

    assert!(
        output.status.success(),
        "python failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
