mod common;

use std::fs;
use std::path::Path;

use serde_json::json;
use webdataset::{
    BasicDecoder, Compression, FieldValue, Result, TarWriter, WriteSample, read_samples,
};
#[cfg(all(feature = "msgpack", feature = "cbor"))]
use webdataset::{Suffix, Value};

#[cfg(all(feature = "msgpack", feature = "cbor"))]
#[test]
fn writer_and_decoder_round_trip_msgpack_and_cbor_fields() -> Result<()> {
    let path = common::temp_path("webdataset-rs-structured", "tar");
    let mut sample = WriteSample::new("structured")?;
    sample.insert("mp", FieldValue::msgpack(json!({"a": 1})))?;
    sample.insert("cbor", FieldValue::cbor(json!({"b": true})))?;

    write_sample(&path, &sample)?;

    let raw = read_samples(path.to_string_lossy())?;
    let decoded = BasicDecoder::new().decode_sample(&raw[0])?;

    assert_eq!(
        decoded.field(&Suffix::new("mp")?),
        Some(&Value::MsgPack(json!({"a": 1})))
    );
    assert_eq!(
        decoded.field(&Suffix::new("cbor")?),
        Some(&Value::Cbor(json!({"b": true})))
    );

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}

#[cfg(not(feature = "msgpack"))]
#[test]
fn msgpack_fields_require_feature_for_writing_and_decoding() -> Result<()> {
    assert_write_error_contains(
        "mp",
        FieldValue::msgpack(json!({"a": 1})),
        "msgpack feature is not enabled",
    )?;
    assert_decode_error_contains(
        "mp",
        vec![0x81, 0xa1, b'a', 0x01],
        "msgpack feature is not enabled",
    )
}

#[cfg(not(feature = "cbor"))]
#[test]
fn cbor_fields_require_feature_for_writing_and_decoding() -> Result<()> {
    assert_write_error_contains(
        "cbor",
        FieldValue::cbor(json!({"b": true})),
        "cbor feature is not enabled",
    )?;
    assert_decode_error_contains(
        "cbor",
        vec![0xa1, 0x61, b'b', 0xf5],
        "cbor feature is not enabled",
    )
}

#[cfg(any(not(feature = "msgpack"), not(feature = "cbor")))]
fn assert_write_error_contains(suffix: &str, value: FieldValue, message: &str) -> Result<()> {
    let path = common::temp_path("webdataset-rs-structured-write-disabled", "tar");
    let mut sample = WriteSample::new("structured")?;
    sample.insert(suffix, value)?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    let error = writer
        .write(&sample)
        .expect_err("structured field should require its feature");

    assert!(error.to_string().contains(message));
    drop(writer);
    let _ = fs::remove_file(path);
    Ok(())
}

#[cfg(any(not(feature = "msgpack"), not(feature = "cbor")))]
fn assert_decode_error_contains(suffix: &str, data: Vec<u8>, message: &str) -> Result<()> {
    let path = common::temp_path("webdataset-rs-structured-decode-disabled", "tar");
    let mut sample = WriteSample::new("structured")?;
    sample.insert(suffix, data)?;
    write_sample(&path, &sample)?;

    let raw = read_samples(path.to_string_lossy())?;
    let error = BasicDecoder::new()
        .decode_sample(&raw[0])
        .expect_err("structured field should require its feature");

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
