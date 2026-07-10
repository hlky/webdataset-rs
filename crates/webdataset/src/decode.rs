//! Basic decoders for raw samples.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[cfg(feature = "gzip")]
use std::io::Read;

#[cfg(feature = "gzip")]
use flate2::read::GzDecoder;

use crate::sample::{Sample, SampleKey, Suffix};
use crate::tenbin::{self, Tensor};
use crate::{Error, Result};

/// Pixel layout used by [`ImageValue`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageColor {
    /// Eight-bit RGBA pixels.
    Rgba8,
}

/// A decoded image value.
///
/// Images are normalized to 8-bit RGBA pixels to keep the public API
/// independent from the optional image backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageValue {
    width: u32,
    height: u32,
    color: ImageColor,
    pixels: Vec<u8>,
}

impl ImageValue {
    /// Creates an image value from raw RGBA8 pixels.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Decode`] when `pixels` does not contain exactly
    /// `width * height * 4` bytes.
    pub fn rgba8(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        let expected = usize::try_from(width)
            .ok()
            .and_then(|width| {
                usize::try_from(height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| Error::decode(None::<String>, "image", "image dimensions overflow"))?;
        if pixels.len() != expected {
            return Err(Error::decode(
                None::<String>,
                "image",
                format!("expected {expected} RGBA8 bytes, got {}", pixels.len()),
            ));
        }

        Ok(Self {
            width,
            height,
            color: ImageColor::Rgba8,
            pixels,
        })
    }

    /// Returns the image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the pixel color layout.
    #[must_use]
    pub fn color(&self) -> ImageColor {
        self.color
    }

    /// Returns the raw pixel bytes.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

/// A decoded field value.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// Raw bytes for fields without a configured decoder.
    Bytes(Vec<u8>),
    /// UTF-8 text.
    Text(String),
    /// Signed integer labels and IDs.
    Int(i64),
    /// JSON decoded with `serde_json`.
    Json(serde_json::Value),
    /// `MessagePack` decoded into a structured value.
    MsgPack(serde_json::Value),
    /// CBOR decoded into a structured value.
    Cbor(serde_json::Value),
    /// One or more `TenBin` tensors.
    Tensors(Vec<Tensor>),
    /// Named tensors decoded from an `.npz` archive.
    TensorMap(BTreeMap<String, Tensor>),
    /// Decoded image pixels.
    Image(ImageValue),
}

/// A sample after basic decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSample {
    key: SampleKey,
    url: String,
    local_path: Option<PathBuf>,
    fields: BTreeMap<Suffix, Value>,
}

impl DecodedSample {
    fn new(sample: &Sample) -> Self {
        Self {
            key: sample.key().clone(),
            url: sample.url().to_owned(),
            local_path: sample.local_path().map(Path::to_path_buf),
            fields: BTreeMap::new(),
        }
    }

    /// Returns the sample key.
    #[must_use]
    pub fn key(&self) -> &SampleKey {
        &self.key
    }

    /// Returns the source URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the local path when known.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }

    /// Returns a decoded value by suffix.
    #[must_use]
    pub fn field(&self, suffix: &Suffix) -> Option<&Value> {
        self.fields.get(suffix)
    }

    /// Iterates over decoded fields in deterministic suffix order.
    pub fn fields(&self) -> impl Iterator<Item = (&Suffix, &Value)> {
        self.fields.iter()
    }
}

/// A decoder for basic `WebDataset` field types.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BasicDecoder {
    only: Option<Vec<Suffix>>,
}

impl BasicDecoder {
    /// Creates a decoder for all fields.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Restricts decoding to a list of suffixes.
    ///
    /// # Errors
    ///
    /// Returns an error if a suffix is invalid.
    pub fn only(fields: impl IntoIterator<Item = impl AsRef<str>>) -> Result<Self> {
        Ok(Self {
            only: Some(
                fields
                    .into_iter()
                    .map(|field| Suffix::new(field.as_ref()))
                    .collect::<Result<Vec<_>>>()?,
            ),
        })
    }

    /// Decodes one sample.
    ///
    /// # Errors
    ///
    /// Returns an error when text, integer, JSON, gzip, image, tensor, or
    /// archive decoding fails.
    pub fn decode_sample(&self, sample: &Sample) -> Result<DecodedSample> {
        let mut decoded = DecodedSample::new(sample);
        for (suffix, data) in sample.fields() {
            let value = if self.should_decode(suffix) {
                Self::decode_field(sample.key(), suffix, data)?
            } else {
                Value::Bytes(data.to_vec())
            };
            decoded.fields.insert(suffix.clone(), value);
        }
        Ok(decoded)
    }

    fn should_decode(&self, suffix: &Suffix) -> bool {
        self.only
            .as_ref()
            .is_none_or(|only| only.iter().any(|field| field == suffix))
    }

    fn decode_field(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
        let (decode_suffix, decode_data) = maybe_gunzip(key, suffix, data)?;
        decode_basic_value(key, suffix, &decode_suffix, &decode_data)
    }
}

/// Decodes samples with [`BasicDecoder`].
pub fn decode_basic<I>(samples: I) -> impl Iterator<Item = Result<DecodedSample>>
where
    I: IntoIterator<Item = Sample>,
{
    let decoder = BasicDecoder::new();
    samples
        .into_iter()
        .map(move |sample| decoder.decode_sample(&sample))
}

fn maybe_gunzip(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<(String, Vec<u8>)> {
    let suffix_text = suffix.as_str();
    if !Path::new(suffix_text)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
    {
        return Ok((suffix_text.to_owned(), data.to_vec()));
    }

    let stripped = suffix_text[..suffix_text.len() - 3].to_owned();
    gunzip(key, suffix, data).map(|data| (stripped, data))
}

#[cfg(feature = "gzip")]
fn gunzip(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Vec<u8>> {
    let mut gzip_reader = GzDecoder::new(data);
    let mut decompressed = Vec::new();
    gzip_reader
        .read_to_end(&mut decompressed)
        .map_err(|source| {
            Error::decode(
                Some(key.as_str()),
                suffix.as_str(),
                format!("gzip decompression failed: {source}"),
            )
        })?;
    Ok(decompressed)
}

#[cfg(not(feature = "gzip"))]
fn gunzip(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Vec<u8>> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "gzip feature is not enabled",
    ))
}

fn decode_basic_value(
    key: &SampleKey,
    original_suffix: &Suffix,
    decode_suffix: &str,
    data: &[u8],
) -> Result<Value> {
    let extension = decode_suffix
        .rsplit('.')
        .next()
        .unwrap_or(decode_suffix)
        .to_ascii_lowercase();

    match extension.as_str() {
        "txt" | "text" | "transcript" => decode_text(key, original_suffix, data),
        "cls" | "cls2" | "index" | "inx" | "id" => decode_int(key, original_suffix, data),
        "json" | "jsn" => decode_json(key, original_suffix, data),
        "mp" | "msg" | "msgpack" => decode_msgpack(key, original_suffix, data),
        "cbor" => decode_cbor(key, original_suffix, data),
        "npy" => decode_npy(key, original_suffix, data),
        "npz" => decode_npz(key, original_suffix, data),
        extension if is_image_extension(extension) => decode_image(key, original_suffix, data),
        "ten" | "tenbin" | "tb" => {
            tenbin::decode_buffer(data)
                .map(Value::Tensors)
                .map_err(|error| {
                    Error::decode(
                        Some(key.as_str()),
                        original_suffix.as_str(),
                        error.to_string(),
                    )
                })
        }
        _ => Ok(Value::Bytes(data.to_vec())),
    }
}

#[cfg(feature = "numpy")]
fn decode_npy(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    crate::numpy::decode_npy_tensor(data)
        .map(|tensor| Value::Tensors(vec![tensor]))
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

#[cfg(not(feature = "numpy"))]
fn decode_npy(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Value> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "numpy feature is not enabled",
    ))
}

#[cfg(feature = "numpy")]
fn decode_npz(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    crate::numpy::decode_npz_tensors(data)
        .map(Value::TensorMap)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

#[cfg(not(feature = "numpy"))]
fn decode_npz(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Value> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "numpy feature is not enabled",
    ))
}

fn decode_text(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    String::from_utf8(data.to_vec())
        .map(Value::Text)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

fn decode_int(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(data)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))?;
    text.trim()
        .parse::<i64>()
        .map(Value::Int)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

fn decode_json(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    serde_json::from_slice(data)
        .map(Value::Json)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

#[cfg(feature = "msgpack")]
fn decode_msgpack(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    rmp_serde::from_slice(data)
        .map(Value::MsgPack)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

#[cfg(not(feature = "msgpack"))]
fn decode_msgpack(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Value> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "msgpack feature is not enabled",
    ))
}

#[cfg(feature = "cbor")]
fn decode_cbor(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    ciborium::de::from_reader(std::io::Cursor::new(data))
        .map(Value::Cbor)
        .map_err(|source| Error::decode(Some(key.as_str()), suffix.as_str(), source.to_string()))
}

#[cfg(not(feature = "cbor"))]
fn decode_cbor(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Value> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "cbor feature is not enabled",
    ))
}

fn is_image_extension(extension: &str) -> bool {
    matches!(
        extension,
        "apng"
            | "bmp"
            | "gif"
            | "ico"
            | "jpeg"
            | "jpg"
            | "jpe"
            | "jfif"
            | "pbm"
            | "pgm"
            | "png"
            | "pnm"
            | "ppm"
            | "qoi"
            | "tif"
            | "tiff"
            | "webp"
    )
}

#[cfg(feature = "image")]
fn decode_image(key: &SampleKey, suffix: &Suffix, data: &[u8]) -> Result<Value> {
    let image = image::load_from_memory(data).map_err(|source| {
        Error::decode(
            Some(key.as_str()),
            suffix.as_str(),
            format!("image decoding failed: {source}"),
        )
    })?;
    let rgba = image.to_rgba8();
    ImageValue::rgba8(rgba.width(), rgba.height(), rgba.into_raw()).map(Value::Image)
}

#[cfg(not(feature = "image"))]
fn decode_image(key: &SampleKey, suffix: &Suffix, _data: &[u8]) -> Result<Value> {
    Err(Error::decode(
        Some(key.as_str()),
        suffix.as_str(),
        "image feature is not enabled",
    ))
}

#[cfg(test)]
mod tests {
    use super::{BasicDecoder, ImageColor, ImageValue, Value};
    use crate::sample::{Sample, SampleKey, Suffix};
    use crate::tenbin::{DType, Tensor, encode_buffer};

    fn raw_sample() -> Sample {
        Sample::new(
            SampleKey::new("a").expect("valid key"),
            "memory".to_owned(),
            None,
        )
    }

    #[test]
    fn basic_decoder_decodes_text_int_json_and_tenbin() {
        let mut sample = raw_sample();
        sample
            .insert(Suffix::new("txt").expect("valid suffix"), b"hello".to_vec())
            .expect("insert text");
        sample
            .insert(Suffix::new("cls").expect("valid suffix"), b"7".to_vec())
            .expect("insert class");
        sample
            .insert(
                Suffix::new("json").expect("valid suffix"),
                br#"{"ok":true}"#.to_vec(),
            )
            .expect("insert json");
        let tensor = Tensor::new(DType::Uint8, [3], [1u8, 2, 3], "").expect("valid tensor");
        sample
            .insert(
                Suffix::new("ten").expect("valid suffix"),
                encode_buffer(std::slice::from_ref(&tensor)).expect("encode tenbin"),
            )
            .expect("insert tenbin");

        let decoded = BasicDecoder::new()
            .decode_sample(&sample)
            .expect("decode sample");

        assert_eq!(
            decoded.field(&Suffix::new("txt").expect("valid suffix")),
            Some(&Value::Text("hello".to_owned()))
        );
        assert_eq!(
            decoded.field(&Suffix::new("cls").expect("valid suffix")),
            Some(&Value::Int(7))
        );
        assert!(matches!(
            decoded.field(&Suffix::new("json").expect("valid suffix")),
            Some(Value::Json(value)) if value["ok"] == true
        ));
        assert_eq!(
            decoded.field(&Suffix::new("ten").expect("valid suffix")),
            Some(&Value::Tensors(vec![tensor]))
        );
    }

    #[cfg(not(feature = "numpy"))]
    #[test]
    fn basic_decoder_requires_numpy_feature_for_npy() {
        let mut sample = raw_sample();
        sample
            .insert(Suffix::new("npy").expect("valid suffix"), Vec::new())
            .expect("insert npy");

        let error = BasicDecoder::new()
            .decode_sample(&sample)
            .expect_err("numpy feature should be required");

        assert!(error.to_string().contains("numpy feature is not enabled"));
    }

    #[cfg(feature = "gzip")]
    #[test]
    fn basic_decoder_continues_after_gzip() {
        use std::io::Write;

        use flate2::Compression;
        use flate2::write::GzEncoder;

        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(b"hello\n").expect("write gzip");
        let compressed = encoder.finish().expect("finish gzip");

        let mut sample = raw_sample();
        sample
            .insert(Suffix::new("txt.gz").expect("valid suffix"), compressed)
            .expect("insert gzip text");
        let decoded = BasicDecoder::new()
            .decode_sample(&sample)
            .expect("decode sample");

        assert_eq!(
            decoded.field(&Suffix::new("txt.gz").expect("valid suffix")),
            Some(&Value::Text("hello\n".to_owned()))
        );
    }

    #[test]
    fn image_value_validates_pixel_length() {
        let image = ImageValue::rgba8(2, 1, vec![255; 8]).expect("valid RGBA8 image");

        assert_eq!(image.width(), 2);
        assert_eq!(image.height(), 1);
        assert_eq!(image.color(), ImageColor::Rgba8);
        assert_eq!(image.pixels().len(), 8);
    }

    #[cfg(all(feature = "msgpack", feature = "cbor"))]
    #[test]
    fn basic_decoder_decodes_msgpack_and_cbor() {
        use serde_json::json;

        let mut cbor = Vec::new();
        ciborium::ser::into_writer(&json!({"c": true}), &mut cbor).expect("encode cbor");

        let mut sample = raw_sample();
        sample
            .insert(
                Suffix::new("mp").expect("valid suffix"),
                rmp_serde::to_vec(&json!({"a": 1})).expect("encode msgpack"),
            )
            .expect("insert msgpack");
        sample
            .insert(Suffix::new("cbor").expect("valid suffix"), cbor)
            .expect("insert cbor");

        let decoded = BasicDecoder::new()
            .decode_sample(&sample)
            .expect("decode sample");

        assert!(matches!(
            decoded.field(&Suffix::new("mp").expect("valid suffix")),
            Some(Value::MsgPack(value)) if value["a"] == 1
        ));
        assert!(matches!(
            decoded.field(&Suffix::new("cbor").expect("valid suffix")),
            Some(Value::Cbor(value)) if value["c"] == true
        ));
    }
}
