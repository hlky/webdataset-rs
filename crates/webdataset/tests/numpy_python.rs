#![cfg(feature = "numpy")]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use webdataset::{
    DType, FieldValue, Tensor, Value, decode_npy_tensor, decode_npz_tensors, encode_npy_tensor,
    encode_npz_tensors,
};

#[test]
fn numpy_formats_round_trip_across_python() {
    let py_array_path = common::temp_path("webdataset-rs-python", "npy");
    let py_archive_path = common::temp_path("webdataset-rs-python", "npz");
    let rust_array_path = common::temp_path("webdataset-rs-rust", "npy");
    let rust_archive_path = common::temp_path("webdataset-rs-rust", "npz");

    run_python(&format!(
        r#"
import numpy as np
np.save(r"{npy}", np.arange(6, dtype=np.float32).reshape(2, 3))
np.savez_compressed(r"{npz}", a=np.array([1, 2, 3], dtype=np.uint8), b=np.array([4, 5], dtype=np.int64))
"#,
        npy = py_array_path.to_string_lossy().replace('\\', "/"),
        npz = py_archive_path.to_string_lossy().replace('\\', "/"),
    ));

    let tensor = decode_npy_tensor(fs::read(&py_array_path).expect("read python npy"))
        .expect("decode python npy");
    assert_eq!(tensor.dtype(), DType::Float32);
    assert_eq!(tensor.shape(), [2, 3]);
    assert_eq!(tensor.data().len(), 6 * DType::Float32.item_size());

    let tensors = decode_npz_tensors(fs::read(&py_archive_path).expect("read python npz"))
        .expect("decode python npz");
    assert_eq!(tensors["a"].dtype(), DType::Uint8);
    assert_eq!(tensors["a"].shape(), [3]);
    assert_eq!(tensors["a"].data(), [1, 2, 3]);
    assert_eq!(tensors["b"].dtype(), DType::Int64);
    assert_eq!(tensors["b"].shape(), [2]);

    let rust_tensor = Tensor::new(
        DType::Int32,
        [2, 2],
        [1i32, 2, 3, 4]
            .into_iter()
            .flat_map(i32::to_ne_bytes)
            .collect::<Vec<_>>(),
        "",
    )
    .expect("valid tensor");
    fs::write(
        &rust_array_path,
        encode_npy_tensor(&rust_tensor).expect("encode npy"),
    )
    .expect("write rust npy");

    let mut rust_tensors = BTreeMap::new();
    rust_tensors.insert(
        "x".to_owned(),
        Tensor::new(
            DType::Uint16,
            [3],
            [9u16, 10, 11]
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect::<Vec<_>>(),
            "",
        )
        .expect("valid tensor"),
    );
    fs::write(
        &rust_archive_path,
        encode_npz_tensors(&rust_tensors).expect("encode npz"),
    )
    .expect("write rust npz");

    run_python(&format!(
        r#"
import numpy as np
npy = np.load(r"{npy}")
assert npy.dtype.name == "int32", npy.dtype
assert npy.shape == (2, 2), npy.shape
assert npy.tolist() == [[1, 2], [3, 4]], npy.tolist()
npz = dict(np.load(r"{npz}"))
assert set(npz) == {{"x"}}, npz.keys()
assert npz["x"].dtype.name == "uint16", npz["x"].dtype
assert npz["x"].tolist() == [9, 10, 11], npz["x"].tolist()
"#,
        npy = rust_array_path.to_string_lossy().replace('\\', "/"),
        npz = rust_archive_path.to_string_lossy().replace('\\', "/"),
    ));

    fs::remove_file(py_array_path).expect("remove python npy");
    fs::remove_file(py_archive_path).expect("remove python npz");
    fs::remove_file(rust_array_path).expect("remove rust npy");
    fs::remove_file(rust_archive_path).expect("remove rust npz");
}

#[test]
fn basic_decoder_decodes_numpy_fields() {
    let tensor = Tensor::new(DType::Uint8, [2], [4u8, 5], "").expect("valid tensor");
    let mut tensors = BTreeMap::new();
    tensors.insert("label".to_owned(), tensor.clone());

    let mut sample = webdataset::WriteSample::new("numpy").expect("valid sample");
    sample
        .insert("npy", FieldValue::npy(tensor.clone()))
        .expect("insert npy");
    sample
        .insert("npz", FieldValue::npz(tensors))
        .expect("insert npz");

    let path = common::temp_path("webdataset-rs-numpy-tar", "tar");
    let mut writer = webdataset::TarWriter::builder(&path)
        .compression(webdataset::Compression::None)
        .mtime(0)
        .build()
        .expect("writer opens");
    writer.write(&sample).expect("sample writes");
    writer.finish().expect("writer finishes");

    let samples = webdataset::read_samples(path.to_string_lossy()).expect("tar reads");
    let decoded = webdataset::BasicDecoder::new()
        .decode_sample(&samples[0])
        .expect("sample decodes");

    assert_eq!(
        decoded.field(&webdataset::Suffix::new("npy").expect("valid suffix")),
        Some(&Value::Tensors(vec![tensor.clone()]))
    );
    assert!(matches!(
        decoded.field(&webdataset::Suffix::new("npz").expect("valid suffix")),
        Some(Value::TensorMap(values)) if values["label"] == tensor
    ));

    fs::remove_file(path).expect("remove temp tar");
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
