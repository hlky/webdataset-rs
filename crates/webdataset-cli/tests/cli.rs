use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use webdataset::{
    Compression, Suffix, TarWriter, WriteSample, read_samples, read_samples_from_reader,
};

#[test]
fn cli_creates_inspects_validates_and_converts_shards() {
    let root = temp_root("roundtrip");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).expect("create input dir");
    fs::write(input_dir.join("sample.txt"), b"hello").expect("write text field");
    fs::write(input_dir.join("sample.cls"), b"7").expect("write class field");
    let shard = root.join("created.tar");
    let converted = root.join("converted.tar");

    let mut create = command();
    let create = create
        .arg("create")
        .arg(&input_dir)
        .arg(&shard)
        .arg("--mtime")
        .arg("0")
        .output()
        .expect("run create");
    assert_success(&create, "create");

    let mut inspect = command();
    let inspect = inspect
        .arg("inspect")
        .arg("--json")
        .arg(&shard)
        .output()
        .expect("run inspect");
    assert_success(&inspect, "inspect");
    let summary: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("inspect output is json");

    assert_eq!(summary["samples"].as_u64(), Some(1));
    assert_eq!(summary["fields"].as_u64(), Some(2));
    assert_eq!(summary["suffixes"]["cls"].as_u64(), Some(1));
    assert_eq!(summary["suffixes"]["txt"].as_u64(), Some(1));

    let mut validate = command();
    let validate = validate
        .arg("validate")
        .arg(&shard)
        .output()
        .expect("run validate");
    assert_success(&validate, "validate");

    let mut convert = command();
    let convert = convert
        .arg("convert")
        .arg(&shard)
        .arg(&converted)
        .arg("--mtime")
        .arg("0")
        .output()
        .expect("run convert");
    assert_success(&convert, "convert");

    let mut validate_converted = command();
    let validate_converted = validate_converted
        .arg("validate")
        .arg(&converted)
        .output()
        .expect("run validate converted");
    assert_success(&validate_converted, "validate converted");

    fs::remove_dir_all(root).expect("remove temp root");
}

#[test]
fn cli_create_can_write_tar_to_stdout() {
    let root = temp_root("stdout");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).expect("create input dir");
    fs::write(input_dir.join("sample.txt"), b"hello stdout").expect("write text field");

    let mut create = command();
    let create = create
        .arg("create")
        .arg(&input_dir)
        .arg("-")
        .arg("--mtime")
        .arg("0")
        .output()
        .expect("run create to stdout");
    assert_success(&create, "create stdout");

    let samples =
        read_samples_from_reader(create.stdout.as_slice(), "stdout").expect("stdout is tar data");
    let text = Suffix::new("txt").expect("valid suffix");

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "sample");
    assert_eq!(samples[0].field(&text), Some(&b"hello stdout"[..]));
    assert!(String::from_utf8_lossy(&create.stderr).contains("created - with 1 samples"));

    fs::remove_dir_all(root).expect("remove temp root");
}

#[test]
fn cli_validate_and_convert_can_read_tar_from_stdin() {
    let root = temp_root("stdin");
    fs::create_dir_all(&root).expect("create temp root");
    let source = root.join("source.tar");
    let converted = root.join("converted.tar");
    write_sample_shard(&source);
    let tar_bytes = fs::read(&source).expect("read source tar bytes");

    let validate = command_with_stdin(&["validate", "-"], &tar_bytes);
    assert_success(&validate, "validate stdin");
    assert!(String::from_utf8_lossy(&validate.stdout).contains("-: ok (1 samples)"));

    let mut convert = command();
    convert
        .arg("convert")
        .arg("-")
        .arg(&converted)
        .arg("--mtime")
        .arg("0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let convert = run_with_stdin(&mut convert, &tar_bytes);
    assert_success(&convert, "convert stdin");

    let samples = read_samples(converted.to_string_lossy()).expect("read converted tar");
    let text = Suffix::new("txt").expect("valid suffix");

    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].key().as_str(), "stdin-sample");
    assert_eq!(samples[0].field(&text), Some(&b"hello stdin"[..]));

    fs::remove_dir_all(root).expect("remove temp root");
}

fn command() -> Command {
    Command::new(env!("CARGO_BIN_EXE_webdataset"))
}

fn assert_success(output: &Output, context: &str) {
    assert!(
        output.status.success(),
        "{context} failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn command_with_stdin(args: &[&str], input: &[u8]) -> Output {
    let mut command = command();
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    run_with_stdin(&mut command, input)
}

fn run_with_stdin(command: &mut Command, input: &[u8]) -> Output {
    let mut child = command.spawn().expect("spawn command");
    child
        .stdin
        .as_mut()
        .expect("stdin should be piped")
        .write_all(input)
        .expect("write stdin");
    child.wait_with_output().expect("command exits")
}

fn write_sample_shard(path: &Path) {
    let mut sample = WriteSample::new("stdin-sample").expect("valid key");
    sample
        .insert("txt", "hello stdin")
        .expect("valid text field");

    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()
        .expect("writer opens");
    writer.write(&sample).expect("sample writes");
    writer.finish().expect("writer finishes");
}

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "webdataset-cli-{name}-{}-{nanos}",
        std::process::id()
    ))
}
