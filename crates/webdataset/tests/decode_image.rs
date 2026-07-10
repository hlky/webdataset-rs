mod common;

#[cfg(not(feature = "image"))]
use std::fs;

#[cfg(not(feature = "image"))]
use webdataset::{BasicDecoder, Compression, Result, TarWriter, WriteSample, read_samples};
#[cfg(feature = "image")]
use webdataset::{BasicDecoder, ImageColor, Suffix, Value, read_samples};

#[cfg(all(feature = "gzip", feature = "image"))]
#[test]
fn basic_decoder_decodes_python_fixture_image_dimensions() {
    let fixture = common::python_testdata_path("imagenet-000000.tgz");
    let samples = read_samples(fixture.to_string_lossy()).expect("fixture should read");
    let decoded = BasicDecoder::new()
        .decode_sample(samples.first().expect("first sample"))
        .expect("sample should decode");

    let png = Suffix::new("png").expect("valid suffix");
    let field = decoded.field(&png).expect("decoded PNG field should exist");
    assert!(matches!(field, Value::Image(_)));
    let Value::Image(image) = field else {
        unreachable!("field was checked to be an image");
    };

    assert_eq!(image.width(), 600);
    assert_eq!(image.height(), 793);
    assert_eq!(image.color(), ImageColor::Rgba8);
    assert_eq!(image.pixels().len(), 600 * 793 * 4);
}

#[cfg(not(feature = "image"))]
#[test]
fn basic_decoder_requires_image_feature_for_image_fields() -> Result<()> {
    let path = common::temp_path("webdataset-rs-image-disabled", "tar");
    let mut sample = WriteSample::new("image-disabled")?;
    sample.insert("png", b"png bytes".to_vec())?;

    let mut writer = TarWriter::builder(&path)
        .compression(Compression::None)
        .mtime(0)
        .build()?;
    writer.write(&sample)?;
    writer.finish()?;

    let samples = read_samples(path.to_string_lossy())?;
    let error = BasicDecoder::new()
        .decode_sample(&samples[0])
        .expect_err("image fields should require the image feature");

    assert!(error.to_string().contains("image feature is not enabled"));

    fs::remove_file(path).expect("remove temp tar");
    Ok(())
}
