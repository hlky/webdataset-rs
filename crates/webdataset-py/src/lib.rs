//! Python bindings for the `webdataset` Rust crate.

use std::path::PathBuf;

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator};
use webdataset::{Sample, TarReadOptions, TarWriter, WebDataset, WriteSample};

/// A raw `WebDataset` iterator exposed to Python.
#[pyclass(module = "webdataset_rs", unsendable)]
#[derive(Debug)]
struct RawDataset {
    inner: WebDataset,
}

#[pymethods]
impl RawDataset {
    /// Opens a raw `WebDataset` iterator.
    #[new]
    #[pyo3(signature = (pattern, *, skip_meta = true))]
    fn new(pattern: &str, skip_meta: bool) -> PyResult<Self> {
        let inner = WebDataset::builder(pattern)
            .read_options(TarReadOptions::new().skip_meta(skip_meta))
            .build()
            .map_err(to_py_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        match slf.inner.next() {
            Some(Ok(sample)) => sample_to_dict(py, &sample).map(Some),
            Some(Err(error)) => Err(to_py_error(error)),
            None => Ok(None),
        }
    }
}

/// Reads all raw samples from one or more shard URLs.
#[pyfunction]
#[pyo3(signature = (pattern, *, skip_meta = true))]
fn read_samples(py: Python<'_>, pattern: &str, skip_meta: bool) -> PyResult<Vec<Py<PyAny>>> {
    let dataset = WebDataset::builder(pattern)
        .read_options(TarReadOptions::new().skip_meta(skip_meta))
        .build()
        .map_err(to_py_error)?;

    dataset
        .map(|sample| {
            sample
                .map_err(to_py_error)
                .and_then(|sample| sample_to_dict(py, &sample))
        })
        .collect()
}

/// Counts raw samples in one or more shard URLs.
#[pyfunction]
#[pyo3(signature = (pattern, *, skip_meta = true))]
fn count_samples(pattern: &str, skip_meta: bool) -> PyResult<usize> {
    let dataset = WebDataset::builder(pattern)
        .read_options(TarReadOptions::new().skip_meta(skip_meta))
        .build()
        .map_err(to_py_error)?;

    let mut count = 0usize;
    for sample in dataset {
        sample.map_err(to_py_error)?;
        count += 1;
    }
    Ok(count)
}

/// Writes raw Python sample dictionaries to a tar shard.
#[pyfunction]
#[pyo3(signature = (path, samples, *, mtime = None))]
fn write_samples(path: PathBuf, samples: &Bound<'_, PyAny>, mtime: Option<u64>) -> PyResult<usize> {
    let mut builder = TarWriter::builder(path);
    if let Some(mtime) = mtime {
        builder = builder.mtime(mtime);
    }
    let mut writer = builder.build().map_err(to_py_error)?;

    let mut count = 0usize;
    let iterator = PyIterator::from_object(samples)?;
    for sample in iterator {
        let sample = sample?;
        let sample = write_sample_from_dict(&sample)?;
        writer.write(&sample).map_err(to_py_error)?;
        count += 1;
    }

    writer.finish().map_err(to_py_error)?;
    Ok(count)
}

fn sample_to_dict(py: Python<'_>, sample: &Sample) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("__key__", sample.key().as_str())?;
    dict.set_item("__url__", sample.url())?;
    if let Some(local_path) = sample.local_path() {
        dict.set_item("__local_path__", local_path.to_string_lossy().as_ref())?;
    }

    for (suffix, data) in sample.fields() {
        dict.set_item(suffix.as_str(), PyBytes::new(py, data))?;
    }

    Ok(dict.into_any().unbind())
}

fn write_sample_from_dict(sample: &Bound<'_, PyAny>) -> PyResult<WriteSample> {
    let dict = sample.cast::<PyDict>()?;
    let key = dict
        .get_item("__key__")?
        .ok_or_else(|| PyValueError::new_err("sample is missing `__key__`"))?
        .extract::<String>()?;
    let mut writable = WriteSample::new(key).map_err(to_py_error)?;

    for (key, value) in dict.iter() {
        let suffix = key.extract::<String>()?;
        if suffix.starts_with("__") {
            continue;
        }
        let field = field_value(&suffix, &value)?;
        writable.insert(&suffix, field).map_err(to_py_error)?;
    }

    Ok(writable)
}

fn field_value(suffix: &str, value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(data) = value.extract::<Vec<u8>>() {
        return Ok(data);
    }
    if let Ok(text) = value.extract::<String>() {
        return Ok(text.into_bytes());
    }

    Err(PyValueError::new_err(format!(
        "field `{suffix}` must be bytes-like or str"
    )))
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "map_err passes owned errors, and this adapter centralizes Python exception mapping"
)]
fn to_py_error(error: webdataset::Error) -> PyErr {
    match error {
        webdataset::Error::Io { .. } => PyIOError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

#[pymodule]
fn webdataset_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RawDataset>()?;
    module.add_function(wrap_pyfunction!(read_samples, module)?)?;
    module.add_function(wrap_pyfunction!(count_samples, module)?)?;
    module.add_function(wrap_pyfunction!(write_samples, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
