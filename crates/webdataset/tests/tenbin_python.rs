mod common;

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use webdataset::{DType, Tensor, decode_tenbin, encode_tenbin};

#[test]
fn tenbin_round_trips_across_python() {
    let python_encoded = common::temp_path("webdataset-rs-python-tenbin", "bin");
    let rust_encoded = common::temp_path("webdataset-rs-rust-tenbin", "bin");

    run_python(&format!(
        r#"
import sys
from pathlib import Path
sys.path.insert(0, r"{python_src}")
import numpy as np
from webdataset import tenbin

arrays = [
    np.arange(6, dtype=np.float32).reshape(2, 3),
    np.array([1, 2, 3], dtype=np.uint8),
]
Path(r"{output}").write_bytes(tenbin.encode_buffer(arrays, infos=["feat", "label"]))
"#,
        python_src = common::python_src_path()
            .to_string_lossy()
            .replace('\\', "/"),
        output = python_encoded.to_string_lossy().replace('\\', "/"),
    ));

    let bytes = fs::read(&python_encoded).expect("read python tenbin");
    let decoded = decode_tenbin(&bytes).expect("decode python tenbin");
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].dtype(), DType::Float32);
    assert_eq!(decoded[0].shape(), [2, 3]);
    assert_eq!(decoded[0].info(), "feat");
    assert_eq!(decoded[0].data().len(), 6 * DType::Float32.item_size());
    assert_eq!(decoded[1].dtype(), DType::Uint8);
    assert_eq!(decoded[1].shape(), [3]);
    assert_eq!(decoded[1].info(), "label");
    assert_eq!(decoded[1].data(), [1, 2, 3]);

    let mut rust_data = Vec::new();
    rust_data.extend_from_slice(&0.0f64.to_ne_bytes());
    rust_data.extend_from_slice(&1.5f64.to_ne_bytes());
    let rust_tensor = Tensor::new(DType::Float64, [2], rust_data, "out").expect("valid tensor");
    fs::write(
        &rust_encoded,
        encode_tenbin(&[rust_tensor]).expect("encode rust tenbin"),
    )
    .expect("write rust tenbin");

    run_python(&format!(
        r#"
import sys
from pathlib import Path
sys.path.insert(0, r"{python_src}")
from webdataset import tenbin

arrays, infos = tenbin.decode_buffer(Path(r"{input}").read_bytes(), infos=True)
assert infos == ["out"], infos
assert len(arrays) == 1, len(arrays)
assert arrays[0].dtype.name == "float64", arrays[0].dtype
assert arrays[0].shape == (2,), arrays[0].shape
assert arrays[0].tolist() == [0.0, 1.5], arrays[0].tolist()
"#,
        python_src = common::python_src_path()
            .to_string_lossy()
            .replace('\\', "/"),
        input = rust_encoded.to_string_lossy().replace('\\', "/"),
    ));

    fs::remove_file(python_encoded).expect("remove python tenbin");
    fs::remove_file(rust_encoded).expect("remove rust tenbin");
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
