use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("crate should live under crates/webdataset-py")
        .to_path_buf()
}

fn python_exe() -> PathBuf {
    let workspace = workspace_root();
    let venv_python = workspace
        .parent()
        .expect("workspace should have a parent")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");

    if venv_python.is_file() {
        venv_python
    } else {
        PathBuf::from("python")
    }
}

fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| workspace_root().join("target"), PathBuf::from)
}

fn extension_library_path() -> PathBuf {
    let library = if cfg!(windows) {
        "webdataset_rs.dll"
    } else if cfg!(target_os = "macos") {
        "libwebdataset_rs.dylib"
    } else {
        "libwebdataset_rs.so"
    };

    target_dir().join("debug").join(library)
}

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("{name}-{}-{nanos}", std::process::id()))
}

fn extension_suffix() -> String {
    let output = Command::new(python_exe())
        .arg("-c")
        .arg("import importlib.machinery; print(importlib.machinery.EXTENSION_SUFFIXES[0])")
        .output()
        .expect("python should report extension suffixes");

    assert!(
        output.status.success(),
        "python suffix query failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    String::from_utf8(output.stdout)
        .expect("python suffix should be UTF-8")
        .trim()
        .to_owned()
}

#[test]
fn python_imports_extension_and_round_trips_raw_samples() {
    let build_output =
        Command::new(std::env::var_os("CARGO").unwrap_or_else(|| OsStr::new("cargo").into()))
            .arg("build")
            .arg("-p")
            .arg("webdataset-py")
            .arg("--features")
            .arg("extension-module")
            .current_dir(workspace_root())
            .output()
            .expect("cargo should build the Python extension");

    assert!(
        build_output.status.success(),
        "cargo build failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build_output.stdout),
        String::from_utf8_lossy(&build_output.stderr)
    );

    let dir = temp_dir("webdataset-rs-python-smoke");
    fs::create_dir(&dir).expect("temp dir should be created");
    let suffix = extension_suffix();
    let module_path = dir.join(format!("webdataset_rs{suffix}"));
    fs::copy(extension_library_path(), &module_path).expect("extension should copy into temp dir");
    let shard_path = dir.join("sample.tar");

    let script = format!(
        r#"
import pathlib
import sys

sys.path.insert(0, r"{module_dir}")
import webdataset_rs as wds

shard = pathlib.Path(r"{shard_path}")
written = wds.write_samples(str(shard), [{{"__key__": "a", "txt": b"hello", "cls": "3"}}], mtime=0)
assert written == 1, written

samples = wds.read_samples(str(shard))
assert len(samples) == 1, samples
assert samples[0]["__key__"] == "a", samples
assert samples[0]["txt"] == b"hello", samples
assert samples[0]["cls"] == b"3", samples
assert wds.count_samples(str(shard)) == 1
assert [sample["txt"] for sample in wds.RawDataset(str(shard))] == [b"hello"]
print("ok")
"#,
        module_dir = dir.to_string_lossy().replace('\\', "/"),
        shard_path = shard_path.to_string_lossy().replace('\\', "/"),
    );

    let output = Command::new(python_exe())
        .arg("-c")
        .arg(script)
        .output()
        .expect("python should run smoke script");

    fs::remove_dir_all(&dir).expect("temp dir should be removed");

    assert!(
        output.status.success(),
        "python smoke test failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
