//! The Python module `vad_rust`, compiled only with the `python` feature.
//! maturin builds it into a wheel (`pyproject.toml`); `vad_rust.pyi` is its
//! type stub and has to be kept in step with this file by hand.

use std::sync::Mutex;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{CONTEXT_SIZE, SAMPLE_RATE, SileroVad as RustSileroVad, VadError, WINDOW_SIZE};

/// How many windows `process_audio` runs between two checks for Ctrl-C:
/// about 16 s of audio, a small fraction of a second of work.
const WINDOWS_PER_STEP: usize = 512;

/// Streaming Silero VAD for one 16 kHz mono stream.
///
/// Every method releases the GIL while the model runs, and takes the lock
/// only after releasing it, so a thread waiting for the detector never holds
/// up the interpreter. A call holds the lock from start to end: calls on one
/// detector run one at a time, whole.
#[pyclass(module = "vad_rust", frozen)]
struct SileroVad {
    inner: Mutex<RustSileroVad>,
}

impl SileroVad {
    fn with<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut RustSileroVad) -> T + Send) -> T {
        py.detach(|| {
            let mut vad = self
                .inner
                .lock()
                .expect("an earlier call on this detector panicked");
            f(&mut vad)
        })
    }
}

#[pymethods]
impl SileroVad {
    #[new]
    fn new(py: Python<'_>) -> Self {
        let inner = py.detach(RustSileroVad::default);
        Self {
            inner: Mutex::new(inner),
        }
    }

    /// Forgets everything heard so far.
    fn reset(&self, py: Python<'_>) {
        self.with(py, |vad| vad.reset());
    }

    /// Speech probability (0.0 to 1.0) of the next window of the stream.
    fn process(&self, py: Python<'_>, window: PyReadonlyArray1<'_, f32>) -> PyResult<f32> {
        // Copied while the GIL is held: once it is released, other Python
        // code may write to the array.
        let window = window.as_slice()?;
        let window: [f32; WINDOW_SIZE] = window.try_into().map_err(|_| {
            value_error(VadError::InvalidWindowSize {
                expected: WINDOW_SIZE,
                found: window.len(),
            })
        })?;
        self.with(py, |vad| vad.process(&window))
            .map_err(value_error)
    }

    /// One speech probability per window of `audio`, continuing the stream.
    fn process_audio<'py>(
        &self,
        py: Python<'py>,
        audio: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        // Copied whole while the GIL is held: once it is released, other
        // Python code may write to the array, which a Rust slice over it must
        // never see.
        let audio = audio.as_slice()?.to_vec();
        // One lock for the whole call, so no other call on this detector can
        // run between two steps and disturb the stream.
        let probabilities = self.with(py, |vad| {
            let mut probabilities = Vec::with_capacity(audio.len().div_ceil(WINDOW_SIZE));
            // A whole number of windows per step, so only the very last window
            // of `audio` can be short and get padded.
            for step in audio.chunks(WINDOWS_PER_STEP * WINDOW_SIZE) {
                // Taking the GIL with the lock held cannot deadlock: `with`
                // is the only place that waits for the lock, and it waits
                // without the GIL.
                Python::attach(|py| py.check_signals())?;
                probabilities.extend(vad.process_audio(step));
            }
            PyResult::Ok(probabilities)
        })?;
        Ok(probabilities.into_pyarray(py))
    }
}

fn value_error(error: VadError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pymodule]
#[pyo3(name = "vad_rust")]
fn vad_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SileroVad>()?;
    module.add("SAMPLE_RATE", SAMPLE_RATE)?;
    module.add("WINDOW_SIZE", WINDOW_SIZE)?;
    module.add("CONTEXT_SIZE", CONTEXT_SIZE)?;
    Ok(())
}
