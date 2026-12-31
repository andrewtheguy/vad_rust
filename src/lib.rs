//! Silero VAD (v6.3, 16 kHz) running on [Burn](https://burn.dev).
//!
//! The network itself is not written by hand: `src/model/silero_vad_16k.rs` is
//! Burn code that `burn-onnx` generated from the 16 kHz ONNX model shipped with
//! the `silero-vad` 6.3 Python package, and `src/model/silero_vad_16k.bpk`
//! holds its weights, which are embedded in the binary. Both are checked in,
//! so building and running need neither the ONNX file nor a conversion step
//! (`convert/` regenerates them). This file adds the streaming state the model
//! leaves to the caller: the LSTM state and the 64 samples of context carried
//! from one window to the next.
//!
//! The `python` feature adds a Python module with the same API (`src/python.rs`),
//! which maturin builds into a wheel.
//!
//! ```no_run
//! use vad_rust::{SileroVad, WINDOW_SIZE};
//!
//! let mut vad = SileroVad::default();
//! let audio = vec![0.0f32; 16_000]; // 16 kHz mono, samples in -1.0..=1.0
//! for window in audio.chunks_exact(WINDOW_SIZE) {
//!     let probability = vad.process(window).unwrap();
//!     println!("{probability:.3}");
//! }
//! ```

use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};

/// The Burn model generated from the ONNX file by `burn-onnx`, checked in as generated.
#[rustfmt::skip]
#[allow(clippy::all)]
#[path = "model/silero_vad_16k.rs"]
pub mod model;

#[cfg(feature = "python")]
mod python;

/// Weights of [`model::Model`] in Burn's burnpack format.
static WEIGHTS: &[u8] = include_bytes!("model/silero_vad_16k.bpk");

/// The only sample rate this model accepts.
pub const SAMPLE_RATE: usize = 16_000;
/// Samples per window: 32 ms at 16 kHz. [`SileroVad::process`] takes exactly this many.
pub const WINDOW_SIZE: usize = 512;
/// Samples of the previous window that are fed in again ahead of the next one.
pub const CONTEXT_SIZE: usize = 64;

const STATE_SIZE: usize = 128;

/// An error from [`SileroVad::process`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadError {
    /// The window did not hold exactly [`WINDOW_SIZE`] samples.
    InvalidWindowSize { expected: usize, found: usize },
}

impl core::fmt::Display for VadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidWindowSize { expected, found } => {
                write!(f, "window has {found} samples, expected {expected}")
            }
        }
    }
}

impl std::error::Error for VadError {}

/// Streaming Silero VAD for one 16 kHz mono stream.
///
/// Feed consecutive [`WINDOW_SIZE`]-sample windows to [`process`](Self::process);
/// each call returns the probability that the window holds speech. The model is
/// stateful, so call [`reset`](Self::reset) before starting an unrelated stream.
pub struct SileroVad {
    model: model::Model,
    device: Device,
    state: Tensor<3>,
    context: [f32; CONTEXT_SIZE],
}

impl Default for SileroVad {
    /// Loads the model on Burn's CPU backend, `flex`.
    ///
    /// The device is named outright instead of taken from [`Device::default`],
    /// which prefers any GPU backend enabled anywhere in the build and obeys
    /// the `BURN_DEVICE` environment variable. Without this crate's `flex`
    /// feature there is no CPU backend to name, and it falls back to
    /// [`Device::default`]; use [`SileroVad::new`] to choose a device.
    fn default() -> Self {
        Self::new(&default_device())
    }
}

#[cfg(feature = "flex")]
fn default_device() -> Device {
    Device::flex()
}

#[cfg(not(feature = "flex"))]
fn default_device() -> Device {
    Device::default()
}

impl SileroVad {
    /// Loads the model, with its embedded weights, on `device`.
    pub fn new(device: &Device) -> Self {
        Self {
            model: model::Model::from_bytes(Bytes::from_bytes_vec(WEIGHTS.to_vec()), device),
            device: device.clone(),
            state: zero_state(device),
            context: [0.0; CONTEXT_SIZE],
        }
    }

    /// Forgets everything heard so far.
    pub fn reset(&mut self) {
        self.state = zero_state(&self.device);
        self.context = [0.0; CONTEXT_SIZE];
    }

    /// Returns the speech probability (0.0 to 1.0) of the next window of the stream.
    ///
    /// `window` must hold exactly [`WINDOW_SIZE`] samples of 16 kHz mono audio
    /// in the range -1.0 to 1.0.
    pub fn process(&mut self, window: &[f32]) -> Result<f32, VadError> {
        if window.len() != WINDOW_SIZE {
            return Err(VadError::InvalidWindowSize {
                expected: WINDOW_SIZE,
                found: window.len(),
            });
        }

        let mut samples = Vec::with_capacity(CONTEXT_SIZE + WINDOW_SIZE);
        samples.extend_from_slice(&self.context);
        samples.extend_from_slice(window);
        self.context
            .copy_from_slice(&window[WINDOW_SIZE - CONTEXT_SIZE..]);

        let input = Tensor::<2>::from_data(
            TensorData::new(samples, [1, CONTEXT_SIZE + WINDOW_SIZE]),
            (&self.device, DType::F32),
        );
        let (output, state) = self
            .model
            .forward(input, self.state.clone(), SAMPLE_RATE as i64);
        self.state = state;

        let probability = output
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("model output is f32");
        Ok(probability[0])
    }

    /// Returns one speech probability per window of `audio`, continuing the current stream.
    ///
    /// A last window shorter than [`WINDOW_SIZE`] is padded with zeros, as the
    /// Python package's `audio_forward` does.
    pub fn process_audio(&mut self, audio: &[f32]) -> Vec<f32> {
        let mut probabilities = Vec::with_capacity(audio.len().div_ceil(WINDOW_SIZE));
        let mut padded = [0.0f32; WINDOW_SIZE];
        for chunk in audio.chunks(WINDOW_SIZE) {
            let window = if chunk.len() == WINDOW_SIZE {
                chunk
            } else {
                padded[..chunk.len()].copy_from_slice(chunk);
                &padded[..]
            };
            probabilities.push(
                self.process(window)
                    .expect("window has WINDOW_SIZE samples"),
            );
        }
        probabilities
    }
}

fn zero_state(device: &Device) -> Tensor<3> {
    Tensor::<3>::zeros([2, 1, STATE_SIZE], (device, DType::F32))
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;

    /// `Device::default()` would pick a GPU backend that another crate of the
    /// build enabled; the detector must stay on the CPU one.
    #[test]
    fn default_runs_on_the_flex_device() {
        assert_eq!(SileroVad::default().device, Device::flex());
    }
}
