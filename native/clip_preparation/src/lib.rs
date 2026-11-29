//! Private Python bindings for local clip preparation.

mod reader;

use std::{collections::BTreeMap, ffi::CStr, path::Path, ptr, sync::Mutex};

use ffmpeg_next::ffi;
use pyo3::{
    create_exception,
    exceptions::{PyOSError, PyOverflowError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyInt},
};
use reader::{JpegError, Metadata, Reader, Sample};

create_exception!(homesec._native_media, ClipOpenError, PyOSError);

#[pyclass(module = "homesec._native_media", frozen, get_all)]
struct ClipMetadata {
    frame_count: i64,
    width: u32,
    height: u32,
    fps: f64,
}

impl From<Metadata> for ClipMetadata {
    fn from(value: Metadata) -> Self {
        Self {
            frame_count: value.frame_count,
            width: value.width,
            height: value.height,
            fps: value.fps,
        }
    }
}

#[pyclass(module = "homesec._native_media", frozen, get_all)]
struct BgrSample {
    data: Py<PyBytes>,
    width: u32,
    height: u32,
    timestamp_ms: f64,
}

#[pyclass(module = "homesec._native_media", frozen, get_all)]
struct JpegSample {
    data: Py<PyBytes>,
    width: u32,
    height: u32,
    timestamp_ms: f64,
}

#[pyclass(module = "homesec._native_media", frozen)]
struct ClipReader {
    inner: Mutex<Option<Reader>>,
}

impl ClipReader {
    fn with_reader<T>(&self, operation: impl FnOnce(&mut Reader) -> T) -> Result<T, &'static str> {
        let mut guard = self.inner.lock().map_err(|_| "Clip reader state failed")?;
        Ok(operation(guard.as_mut().ok_or("Clip reader is closed")?))
    }
}

#[pymethods]
impl ClipReader {
    #[new]
    fn new(py: Python<'_>, path: String) -> PyResult<Self> {
        let reader = py
            .detach(|| Reader::open(Path::new(&path)))
            .map_err(ClipOpenError::new_err)?;
        Ok(Self {
            inner: Mutex::new(Some(reader)),
        })
    }

    fn metadata(&self, py: Python<'_>) -> PyResult<ClipMetadata> {
        py.detach(|| self.with_reader(|reader| reader.metadata().into()))
            .map_err(PyRuntimeError::new_err)
    }

    fn read_bgr(&self, py: Python<'_>, index: i64) -> PyResult<Option<BgrSample>> {
        let sample = py
            .detach(|| self.with_reader(|reader| reader.read_bgr(index)))
            .map_err(PyRuntimeError::new_err)?
            .map_err(PyRuntimeError::new_err)?;
        Ok(sample.map(
            |Sample {
                 data,
                 width,
                 height,
                 timestamp_ms,
             }| BgrSample {
                data: PyBytes::new(py, &data).unbind(),
                width,
                height,
                timestamp_ms,
            },
        ))
    }

    fn read_jpeg(
        &self,
        py: Python<'_>,
        index: i64,
        max_size: &Bound<'_, PyInt>,
        quality: &Bound<'_, PyInt>,
    ) -> PyResult<Option<JpegSample>> {
        // Oversized positive limits have the same no-upscale result as i64::MAX.
        // A quality overflow matters only when there is a frame to encode.
        let max_size = match max_size.extract::<i64>() {
            Ok(value) => value,
            Err(_) if max_size.gt(0)? => i64::MAX,
            Err(_) => i64::MIN,
        };
        let quality = quality.extract::<i64>().ok();
        let sample = py
            .detach(|| self.with_reader(|reader| reader.read_jpeg(index, max_size, quality)))
            .map_err(PyRuntimeError::new_err)?
            .map_err(|error| match error {
                JpegError::InvalidDimensions => {
                    PyValueError::new_err("height and width must be > 0")
                }
                JpegError::SizeOverflow => {
                    PyOverflowError::new_err("signed integer is less than minimum")
                }
                JpegError::QualityOverflow => {
                    PyOverflowError::new_err("Python int too large to convert to C long")
                }
                JpegError::Preparation(error) => PyRuntimeError::new_err(error),
            })?;
        Ok(sample.map(
            |Sample {
                 data,
                 width,
                 height,
                 timestamp_ms,
             }| JpegSample {
                data: PyBytes::new(py, &data).unbind(),
                width,
                height,
                timestamp_ms,
            },
        ))
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            *self.inner.lock().map_err(|_| "Clip reader state failed")? = None;
            Ok::<(), &'static str>(())
        })
        .map_err(PyRuntimeError::new_err)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}

#[pyfunction]
fn build_info() -> BTreeMap<&'static str, String> {
    // SAFETY: libav owns these version/configuration strings for the process lifetime.
    let (version, configuration) = unsafe {
        (
            CStr::from_ptr(ffi::av_version_info())
                .to_string_lossy()
                .into_owned(),
            CStr::from_ptr(ffi::avcodec_configuration())
                .to_string_lossy()
                .into_owned(),
        )
    };
    [
        ("ffmpeg_version", version),
        ("ffmpeg_configuration", configuration),
        ("build_id", env!("HOMESEC_NATIVE_BUILD_ID").to_owned()),
    ]
    .into()
}

#[pyfunction]
fn available_demuxers() -> Vec<String> {
    reader::format_names()
}

#[pyfunction]
fn available_video_decoders() -> Vec<String> {
    // SAFETY: libav yields static codec definitions. Its opaque iterator
    // cursor is initialized to NULL and is used only in this call.
    unsafe {
        let mut state = ptr::null_mut();
        let mut names = Vec::new();
        loop {
            let codec = ffi::av_codec_iterate(&raw mut state);
            if codec.is_null() {
                break;
            }
            if (*codec).type_ == ffi::AVMediaType::AVMEDIA_TYPE_VIDEO
                && ffi::av_codec_is_decoder(codec) != 0
            {
                names.push(CStr::from_ptr((*codec).name).to_string_lossy().into_owned());
            }
        }
        names
    }
}

#[pymodule]
fn _native_media(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("ClipOpenError", py.get_type::<ClipOpenError>())?;
    module.add_class::<ClipMetadata>()?;
    module.add_class::<ClipReader>()?;
    module.add_class::<BgrSample>()?;
    module.add_class::<JpegSample>()?;
    module.add_function(wrap_pyfunction!(build_info, module)?)?;
    module.add_function(wrap_pyfunction!(available_demuxers, module)?)?;
    module.add_function(wrap_pyfunction!(available_video_decoders, module)?)?;
    Ok(())
}
