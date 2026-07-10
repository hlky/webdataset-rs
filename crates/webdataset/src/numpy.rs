//! `NumPy` `.npy` and `.npz` tensor encoding support.

use std::collections::BTreeMap;
use std::io::{Cursor, Write as _};

use npyz::{Endianness, NpyFile, Order, TypeChar, WriterBuilder};

use crate::tenbin::{DType, Tensor};
use crate::{Error, Result};

/// Decodes a `NumPy` `.npy` buffer into a raw tensor.
///
/// The decoder supports numeric scalar dtypes represented by [`DType`].
/// Object arrays, structured arrays, non-native endian arrays, and Fortran
/// order arrays are rejected rather than silently reinterpreted.
///
/// # Errors
///
/// Returns an error when the NPY header is invalid or describes an unsupported
/// array layout.
pub fn decode_npy_tensor(data: impl AsRef<[u8]>) -> Result<Tensor> {
    let npy = NpyFile::new(Cursor::new(data.as_ref()))
        .map_err(|source| Error::decode(None::<String>, "npy", source.to_string()))?;
    tensor_from_npy(npy)
}

/// Decodes a `NumPy` `.npz` buffer into named raw tensors.
///
/// # Errors
///
/// Returns an error when the archive is invalid, contains unsupported arrays,
/// or cannot be read.
pub fn decode_npz_tensors(data: impl AsRef<[u8]>) -> Result<BTreeMap<String, Tensor>> {
    let mut archive = npyz::npz::NpzArchive::new(Cursor::new(data.as_ref()))
        .map_err(|source| Error::decode(None::<String>, "npz", source.to_string()))?;
    let names = archive
        .array_names()
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    let mut tensors = BTreeMap::new();

    for name in names {
        let Some(npy) = archive
            .by_name(&name)
            .map_err(|source| Error::decode(None::<String>, "npz", source.to_string()))?
        else {
            continue;
        };
        tensors.insert(name, tensor_from_npy(npy)?);
    }

    Ok(tensors)
}

/// Encodes one raw tensor as a `NumPy` `.npy` buffer.
///
/// # Errors
///
/// Returns an error if the tensor dtype cannot be represented as an NPY scalar
/// dtype, or the header cannot be written.
pub fn encode_npy_tensor(tensor: &Tensor) -> Result<Vec<u8>> {
    let dtype = npy_dtype(tensor.dtype())?;
    let mut out = Vec::new();
    npyz::WriteOptions::new_header_only()
        .dtype(dtype)
        .shape(tensor.shape())
        .writer(&mut out)
        .write_header_only()
        .map_err(|source| Error::encode("npy", source.to_string()))?;
    out.extend_from_slice(tensor.data());
    Ok(out)
}

/// Encodes named raw tensors as a `NumPy` `.npz` buffer.
///
/// # Errors
///
/// Returns an error if any tensor cannot be encoded or the zip archive cannot
/// be written.
pub fn encode_npz_tensors(tensors: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    let cursor = Cursor::new(Vec::new());
    let mut writer = npyz::zip::ZipWriter::new(cursor);
    let options = npyz::zip::write::FileOptions::default()
        .compression_method(npyz::zip::CompressionMethod::Deflated);

    for (name, tensor) in tensors {
        writer
            .start_file(npyz::npz::file_name_from_array_name(name), options)
            .map_err(|source| Error::encode("npz", source.to_string()))?;
        writer
            .write_all(&encode_npy_tensor(tensor)?)
            .map_err(|source| Error::encode("npz", source.to_string()))?;
    }

    writer
        .finish()
        .map(std::io::Cursor::into_inner)
        .map_err(|source| Error::encode("npz", source.to_string()))
}

fn tensor_from_npy<R: std::io::Read>(npy: NpyFile<R>) -> Result<Tensor> {
    if npy.uses_pickled_array() {
        return Err(Error::decode(
            None::<String>,
            "npy",
            "pickled object arrays are not supported",
        ));
    }
    if npy.order() != Order::C {
        return Err(Error::decode(
            None::<String>,
            "npy",
            "Fortran-order arrays are not supported",
        ));
    }

    let dtype = tensor_dtype(&npy.dtype())?;
    let shape = npy.shape().to_vec();
    let mut data = Vec::new();
    let mut reader = npy.into_inner();
    std::io::Read::read_to_end(&mut reader, &mut data)
        .map_err(|source| Error::decode(None::<String>, "npy", source.to_string()))?;

    Tensor::new(dtype, shape, data, "")
}

fn tensor_dtype(dtype: &npyz::DType) -> Result<DType> {
    let npyz::DType::Plain(type_str) = dtype else {
        return Err(Error::decode(
            None::<String>,
            "npy",
            "structured and nested array dtypes are not supported",
        ));
    };

    let size = type_str.size_field();
    if size > 1
        && type_str.endianness() != Endianness::Irrelevant
        && type_str.endianness() != Endianness::of_machine()
    {
        return Err(Error::decode(
            None::<String>,
            "npy",
            "non-native endian arrays are not supported",
        ));
    }

    match (type_str.type_char(), size) {
        (TypeChar::Float, 2) => Ok(DType::Float16),
        (TypeChar::Float, 4) => Ok(DType::Float32),
        (TypeChar::Float, 8) => Ok(DType::Float64),
        (TypeChar::Int, 1) => Ok(DType::Int8),
        (TypeChar::Int, 2) => Ok(DType::Int16),
        (TypeChar::Int, 4) => Ok(DType::Int32),
        (TypeChar::Int, 8) => Ok(DType::Int64),
        (TypeChar::Uint, 1) => Ok(DType::Uint8),
        (TypeChar::Uint, 2) => Ok(DType::Uint16),
        (TypeChar::Uint, 4) => Ok(DType::Uint32),
        (TypeChar::Uint, 8) => Ok(DType::Uint64),
        _ => Err(Error::decode(
            None::<String>,
            "npy",
            format!("unsupported dtype `{}`", dtype.descr()),
        )),
    }
}

fn npy_dtype(dtype: DType) -> Result<npyz::DType> {
    let endian = if dtype.item_size() == 1 {
        Endianness::Irrelevant.to_str()
    } else {
        Endianness::of_machine().to_str()
    };
    let type_str = format!("{endian}{}", dtype.short_name())
        .parse::<npyz::TypeStr>()
        .map_err(|source| Error::encode("npy", source.to_string()))?;
    Ok(npyz::DType::new_scalar(type_str))
}
