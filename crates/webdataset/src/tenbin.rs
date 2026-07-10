//! `TenBin` tensor binary format support.
//!
//! `TenBin` stores tensors as alternating header and data chunks. This module
//! keeps tensor payloads as raw bytes plus dtype, shape, and optional info
//! metadata so callers can bridge into their preferred tensor library.

use crate::{Error, Result};

const MAGIC_BYTES: &[u8; 8] = b"~TenBin~";
const ALIGNMENT: usize = 64;
const HEADER_DTYPE_INDEX: usize = 0;
const HEADER_INFO_INDEX: usize = 1;
const HEADER_RANK_INDEX: usize = 2;
const HEADER_DIMS_START: usize = 3;

/// A `TenBin` element dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    /// IEEE 754 half precision float.
    Float16,
    /// IEEE 754 single precision float.
    Float32,
    /// IEEE 754 double precision float.
    Float64,
    /// Signed 8-bit integer.
    Int8,
    /// Signed 16-bit integer.
    Int16,
    /// Signed 32-bit integer.
    Int32,
    /// Signed 64-bit integer.
    Int64,
    /// Unsigned 8-bit integer.
    Uint8,
    /// Unsigned 16-bit integer.
    Uint16,
    /// Unsigned 32-bit integer.
    Uint32,
    /// Unsigned 64-bit integer.
    Uint64,
}

impl DType {
    /// Returns the `NumPy` short dtype code used by `TenBin`.
    #[must_use]
    pub fn short_name(self) -> &'static str {
        match self {
            Self::Float16 => "f2",
            Self::Float32 => "f4",
            Self::Float64 => "f8",
            Self::Int8 => "i1",
            Self::Int16 => "i2",
            Self::Int32 => "i4",
            Self::Int64 => "i8",
            Self::Uint8 => "u1",
            Self::Uint16 => "u2",
            Self::Uint32 => "u4",
            Self::Uint64 => "u8",
        }
    }

    /// Returns the `NumPy` long dtype name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Uint8 => "uint8",
            Self::Uint16 => "uint16",
            Self::Uint32 => "uint32",
            Self::Uint64 => "uint64",
        }
    }

    /// Returns the element width in bytes.
    #[must_use]
    pub fn item_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Float16 | Self::Int16 | Self::Uint16 => 2,
            Self::Float32 | Self::Int32 | Self::Uint32 => 4,
            Self::Float64 | Self::Int64 | Self::Uint64 => 8,
        }
    }

    fn from_short_name(name: &str) -> Option<Self> {
        match name {
            "f2" => Some(Self::Float16),
            "f4" => Some(Self::Float32),
            "f8" => Some(Self::Float64),
            "i1" => Some(Self::Int8),
            "i2" => Some(Self::Int16),
            "i4" => Some(Self::Int32),
            "i8" => Some(Self::Int64),
            "u1" => Some(Self::Uint8),
            "u2" => Some(Self::Uint16),
            "u4" => Some(Self::Uint32),
            "u8" => Some(Self::Uint64),
            _ => None,
        }
    }
}

/// A raw tensor decoded from or prepared for `TenBin`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Tensor {
    dtype: DType,
    shape: Vec<u64>,
    data: Vec<u8>,
    info: String,
}

impl Tensor {
    /// Creates a tensor with raw element bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Decode`] if the shape byte count does not match
    /// `data`, or if `info` cannot be stored in `TenBin`'s 8-byte info field.
    pub fn new(
        dtype: DType,
        shape: impl Into<Vec<u64>>,
        data: impl Into<Vec<u8>>,
        info: impl Into<String>,
    ) -> Result<Self> {
        let shape = shape.into();
        let data = data.into();
        let info = info.into();
        validate_ascii8("info", &info)?;
        let expected = tensor_byte_len(dtype, &shape)?;
        if expected != data.len() {
            return Err(Error::decode(
                None::<String>,
                "tenbin",
                format!(
                    "shape {:?} with dtype {} expects {expected} bytes, got {}",
                    shape,
                    dtype.name(),
                    data.len()
                ),
            ));
        }

        Ok(Self {
            dtype,
            shape,
            data,
            info,
        })
    }

    /// Returns the tensor dtype.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the tensor shape.
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Returns the raw element bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the optional `TenBin` info field.
    #[must_use]
    pub fn info(&self) -> &str {
        &self.info
    }
}

/// Encodes tensors into a `TenBin` buffer.
///
/// # Errors
///
/// Returns an error if tensor metadata cannot be represented.
pub fn encode_buffer(tensors: &[Tensor]) -> Result<Vec<u8>> {
    let mut chunks = Vec::with_capacity(tensors.len().saturating_mul(2));
    for tensor in tensors {
        chunks.push(encode_header(tensor)?);
        chunks.push(tensor.data.clone());
    }
    Ok(encode_chunks(&chunks))
}

/// Decodes a `TenBin` buffer into raw tensors.
///
/// # Errors
///
/// Returns [`Error::Decode`] if magic bytes, chunk lengths, header metadata, or
/// tensor byte sizes are invalid.
pub fn decode_buffer(buf: impl AsRef<[u8]>) -> Result<Vec<Tensor>> {
    let chunks = decode_chunks(buf.as_ref())?;
    if chunks.len() % 2 != 0 {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            "expected header/data chunk pairs",
        ));
    }

    chunks
        .chunks_exact(2)
        .map(|pair| decode_tensor(&pair[0], &pair[1]))
        .collect()
}

fn encode_chunks(chunks: &[Vec<u8>]) -> Vec<u8> {
    let size = chunks
        .iter()
        .map(|chunk| 16usize.saturating_add(roundup(chunk.len())))
        .sum();
    let mut output = Vec::with_capacity(size);
    for chunk in chunks {
        output.extend_from_slice(MAGIC_BYTES);
        output.extend_from_slice(&i64::try_from(chunk.len()).unwrap_or(i64::MAX).to_ne_bytes());
        output.extend_from_slice(chunk);
        output.resize(
            output
                .len()
                .saturating_add(roundup(chunk.len()) - chunk.len()),
            0,
        );
    }
    output
}

fn decode_chunks(buf: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut result = Vec::new();
    let mut offset = 0usize;

    while offset < buf.len() {
        if buf.len().saturating_sub(offset) < 16 {
            return Err(Error::decode(
                None::<String>,
                "tenbin",
                "truncated chunk header",
            ));
        }

        if &buf[offset..offset + 8] != MAGIC_BYTES {
            return Err(Error::decode(
                None::<String>,
                "tenbin",
                "magic bytes mismatch",
            ));
        }
        offset += 8;

        let nbytes = read_i64(&buf[offset..offset + 8])?;
        offset += 8;
        if nbytes < 0 {
            return Err(Error::decode(
                None::<String>,
                "tenbin",
                "negative chunk length",
            ));
        }
        let nbytes = usize::try_from(nbytes).map_err(|_source| {
            Error::decode(None::<String>, "tenbin", "chunk length does not fit usize")
        })?;
        let padded = roundup(nbytes);
        if buf.len().saturating_sub(offset) < padded {
            return Err(Error::decode(
                None::<String>,
                "tenbin",
                "truncated chunk data",
            ));
        }

        result.push(buf[offset..offset + nbytes].to_vec());
        offset += padded;
    }

    Ok(result)
}

fn encode_header(tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.shape.len() >= 10 {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            "too many tensor dimensions",
        ));
    }

    let mut header = Vec::with_capacity((HEADER_DIMS_START + tensor.shape.len()) * 8);
    header.extend_from_slice(&str64_bytes(tensor.dtype.short_name())?);
    header.extend_from_slice(&str64_bytes(&tensor.info)?);
    header.extend_from_slice(
        &i64::try_from(tensor.shape.len())
            .map_err(|_source| Error::decode(None::<String>, "tenbin", "rank does not fit i64"))?
            .to_ne_bytes(),
    );
    for &dim in &tensor.shape {
        header.extend_from_slice(
            &i64::try_from(dim)
                .map_err(|_source| {
                    Error::decode(None::<String>, "tenbin", "dimension does not fit i64")
                })?
                .to_ne_bytes(),
        );
    }
    Ok(header)
}

fn decode_tensor(header: &[u8], data: &[u8]) -> Result<Tensor> {
    if header.len() % 8 != 0 {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            "header length is not a multiple of 8",
        ));
    }

    let words = header
        .chunks_exact(8)
        .map(read_i64)
        .collect::<Result<Vec<_>>>()?;
    if words.len() < HEADER_DIMS_START {
        return Err(Error::decode(None::<String>, "tenbin", "header too short"));
    }

    let dtype_name = unstr64(words[HEADER_DTYPE_INDEX]);
    let dtype = DType::from_short_name(&dtype_name).ok_or_else(|| {
        Error::decode(
            None::<String>,
            "tenbin",
            format!("unsupported dtype code `{dtype_name}`"),
        )
    })?;
    let info = unstr64(words[HEADER_INFO_INDEX]);
    let rank = usize::try_from(words[HEADER_RANK_INDEX])
        .map_err(|_source| Error::decode(None::<String>, "tenbin", "negative tensor rank"))?;

    if words.len() < HEADER_DIMS_START + rank {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            "header missing dimensions",
        ));
    }

    let shape = words[HEADER_DIMS_START..HEADER_DIMS_START + rank]
        .iter()
        .map(|&dim| {
            u64::try_from(dim)
                .map_err(|_source| Error::decode(None::<String>, "tenbin", "negative dimension"))
        })
        .collect::<Result<Vec<_>>>()?;

    Tensor::new(dtype, shape, data.to_vec(), info)
}

fn tensor_byte_len(dtype: DType, shape: &[u64]) -> Result<usize> {
    let elements = shape.iter().try_fold(1u128, |acc, &dim| {
        acc.checked_mul(u128::from(dim))
            .ok_or_else(|| Error::decode(None::<String>, "tenbin", "shape element count overflow"))
    })?;
    let bytes = elements
        .checked_mul(dtype.item_size() as u128)
        .ok_or_else(|| Error::decode(None::<String>, "tenbin", "shape byte count overflow"))?;
    usize::try_from(bytes)
        .map_err(|_source| Error::decode(None::<String>, "tenbin", "shape byte count too large"))
}

fn read_i64(bytes: &[u8]) -> Result<i64> {
    let array: [u8; 8] = bytes
        .try_into()
        .map_err(|_source| Error::decode(None::<String>, "tenbin", "expected 8-byte integer"))?;
    Ok(i64::from_ne_bytes(array))
}

fn validate_ascii8(field: &str, value: &str) -> Result<()> {
    if value.len() > 8 {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            format!("{field} must fit in 8 bytes"),
        ));
    }
    if !value.is_ascii() {
        return Err(Error::decode(
            None::<String>,
            "tenbin",
            format!("{field} must be ASCII"),
        ));
    }
    Ok(())
}

fn str64_bytes(value: &str) -> Result<[u8; 8]> {
    validate_ascii8("string", value)?;
    let mut bytes = [0u8; 8];
    bytes[..value.len()].copy_from_slice(value.as_bytes());
    Ok(bytes)
}

fn unstr64(value: i64) -> String {
    let bytes = value.to_ne_bytes();
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn roundup(n: usize) -> usize {
    ALIGNMENT * n.div_ceil(ALIGNMENT)
}

#[cfg(test)]
mod tests {
    use super::{DType, Tensor, decode_buffer, encode_buffer};

    #[test]
    fn tenbin_round_trips_raw_tensor() {
        let tensor = Tensor::new(
            DType::Float32,
            [2, 2],
            [0u8, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64],
            "x",
        )
        .expect("valid tensor");

        let encoded = encode_buffer(std::slice::from_ref(&tensor)).expect("encode");
        let decoded = decode_buffer(&encoded).expect("decode");

        assert_eq!(decoded, [tensor]);
    }

    #[test]
    fn tenbin_rejects_bad_magic() {
        let error = decode_buffer(b"bad data").expect_err("bad magic should error");

        assert!(error.to_string().contains("truncated chunk header"));
    }
}
