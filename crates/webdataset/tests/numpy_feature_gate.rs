#![cfg(not(feature = "numpy"))]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use webdataset::{
    BasicDecoder, Compression, DType, FieldValue, Result, TarWriter, Tensor, WriteSample,
    read_samples,
};

#[test]
fn numpy_fields_require_feature_for_writing_and_decoding() -> Result<()> {
    let tensor = Tensor::new(DType::Uint8, [2], [1u8, 2], "")?;
    assert_write_error_contains(
        "npy",
        FieldValue::npy(tensor.clone()),
        "numpy feature is not enabled",
    )?;

    let mut tensors = BTreeMap::new();
    tensors.insert("x".to_owned(), tensor);
    assert_write_error_contains(
        "npz",
        FieldValue::npz(tensors),
        "numpy feature is not enabled",
    )?;

    assert_decode_error_contains(
        "npy",
        b"\x93NUMPY\x01\x00\x00\x00".to_vec(),
        "numpy feature is not enabled",
    )?;
    assert_decode_error_contains(
        "npz",
        b"PK\x03\x04".to_vec(),
        "numpy feature is not enabled",
    )
}

fn assert_write_error_contains(suffix: &str, value: FieldValue, message: &str) -> Result<()> {
    let path = common::temp_path("webdataset-rs-numpy-write-disabled", "tar");
    let mut sample = WriteSample::new("numpy")?;
    sample.insert(suffix, value)?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    let error = writer
        .write(&sample)
        .expect_err("numpy field should require its feature");

    assert!(error.to_string().contains(message));
    drop(writer);
    let _ = fs::remove_file(path);
    Ok(())
}

fn assert_decode_error_contains(suffix: &str, data: Vec<u8>, message: &str) -> Result<()> {
    let path = common::temp_path("webdataset-rs-numpy-decode-disabled", "tar");
    let mut sample = WriteSample::new("numpy")?;
    sample.insert(suffix, data)?;
    write_sample(&path, &sample)?;

    let raw = read_samples(path.to_string_lossy())?;
    let error = BasicDecoder::new()
        .decode_sample(&raw[0])
        .expect_err("numpy field should require its feature");

    assert!(error.to_string().contains(message));
    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

fn write_sample(path: &Path, sample: &WriteSample) -> Result<()> {
    let mut writer = TarWriter::builder(path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(sample)?;
    writer.finish()
}
