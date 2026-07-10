#![allow(
    dead_code,
    reason = "integration tests share helpers but each test target uses only a subset"
)]

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) fn repo_parent() -> PathBuf {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    crate_dir
        .ancestors()
        .nth(3)
        .expect("crate should live under crates/webdataset")
        .to_path_buf()
}

pub(crate) fn python_testdata_path(name: impl AsRef<Path>) -> PathBuf {
    repo_parent()
        .join("webdataset")
        .join("testdata")
        .join(name.as_ref())
}

pub(crate) fn python_src_path() -> PathBuf {
    repo_parent().join("webdataset").join("src")
}

pub(crate) fn python_exe() -> PathBuf {
    repo_parent()
        .join(".venv")
        .join("Scripts")
        .join("python.exe")
}

pub(crate) fn temp_path(stem: &str, extension: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("{stem}-{}-{nanos}.{extension}", std::process::id()))
}

pub(crate) fn file_url(path: &Path) -> String {
    let path = path.to_string_lossy().replace('\\', "/");
    if path.starts_with('/') {
        format!("file://{path}")
    } else {
        format!("file:///{path}")
    }
}
