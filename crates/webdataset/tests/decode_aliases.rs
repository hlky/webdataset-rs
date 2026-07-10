mod common;

use std::fs;

use serde_json::json;
use webdataset::{
    BasicDecoder, Compression, Result, Suffix, TarWriter, Value, WriteSample, read_samples,
};

#[test]
fn basic_decoder_decodes_text_int_and_json_aliases() -> Result<()> {
    let path = common::temp_path("webdataset-rs-decode-aliases", "tar");
    let mut sample = WriteSample::new("aliases")?;
    sample.insert("text", "text field")?;
    sample.insert("transcript", "speech field")?;
    sample.insert("cls2", "2")?;
    sample.insert("index", "3")?;
    sample.insert("inx", "4")?;
    sample.insert("id", "5")?;
    sample.insert("jsn", json!({"alias": true}))?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let samples = read_samples(path.to_string_lossy())?;
    let decoded = BasicDecoder::new().decode_sample(&samples[0])?;

    assert_eq!(samples.len(), 1);
    assert_eq!(
        decoded.field(&Suffix::new("text")?),
        Some(&Value::Text("text field".to_owned()))
    );
    assert_eq!(
        decoded.field(&Suffix::new("transcript")?),
        Some(&Value::Text("speech field".to_owned()))
    );
    assert_eq!(decoded.field(&Suffix::new("cls2")?), Some(&Value::Int(2)));
    assert_eq!(decoded.field(&Suffix::new("index")?), Some(&Value::Int(3)));
    assert_eq!(decoded.field(&Suffix::new("inx")?), Some(&Value::Int(4)));
    assert_eq!(decoded.field(&Suffix::new("id")?), Some(&Value::Int(5)));
    assert!(matches!(
        decoded.field(&Suffix::new("jsn")?),
        Some(Value::Json(value)) if value == &json!({"alias": true})
    ));

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[test]
fn basic_decoder_only_leaves_other_fields_as_bytes() -> Result<()> {
    let path = common::temp_path("webdataset-rs-decode-only", "tar");
    let mut sample = WriteSample::new("selective")?;
    sample.insert("txt", "decode me")?;
    sample.insert("json", json!({"kept": "raw"}))?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let samples = read_samples(path.to_string_lossy())?;
    let decoded = BasicDecoder::only(["txt"])?.decode_sample(&samples[0])?;

    assert_eq!(
        decoded.field(&Suffix::new("txt")?),
        Some(&Value::Text("decode me".to_owned()))
    );
    assert_eq!(
        decoded.field(&Suffix::new("json")?),
        Some(&Value::Bytes(br#"{"kept":"raw"}"#.to_vec()))
    );

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}

#[cfg(feature = "gzip")]
#[test]
fn basic_decoder_gzip_predecode_continues_with_alias_suffixes() -> Result<()> {
    let path = common::temp_path("webdataset-rs-decode-gzip-alias", "tar");
    let mut sample = WriteSample::new("gzip-alias")?;
    sample.insert("transcript.gz", "compressed speech")?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let samples = read_samples(path.to_string_lossy())?;
    let decoded = BasicDecoder::new().decode_sample(&samples[0])?;

    assert_eq!(
        decoded.field(&Suffix::new("transcript.gz")?),
        Some(&Value::Text("compressed speech".to_owned()))
    );

    fs::remove_file(&path).expect("remove temp tar");
    Ok(())
}
