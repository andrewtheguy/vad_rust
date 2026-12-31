//! The forward pass the detector runs: the generated model's network, written
//! by hand with each convolution as one matrix product.
//!
//! [`crate::model::Model::forward`] is the code `burn-onnx` generated, and it
//! is correct, but its six `Conv1d` calls dominate the time of a window: the
//! sequences here are at most four positions long, so the convolution
//! routine's fixed cost outweighs its arithmetic several times over. Laying
//! the few positions out as rows and multiplying by the kernel as a matrix
//! gives the same numbers in about half the time (README, "Speed").
//!
//! The weights still come from the generated model, by tensor name, so
//! `convert/` stays the only source of them. The layer sizes and the
//! shortcuts below are tied to this one model; the test at the bottom runs
//! both forward passes side by side and fails if they ever disagree.

use std::ops::Range;

use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::{DType, Device, Tensor, TensorData, s};
use burn_store::ModuleSnapshot;

use crate::model::Model;
use crate::{CONTEXT_SIZE, WINDOW_SIZE};

/// Samples the network sees per window: the context, then the window.
pub(crate) const INPUT_SIZE: usize = CONTEXT_SIZE + WINDOW_SIZE;

/// Samples mirrored past the end of the input before the transform.
const REFLECTED: usize = 64;
/// Samples per frame of the short-time Fourier transform, and between frames.
const FRAME_SIZE: usize = 256;
const HOP_SIZE: usize = 128;
/// Frames in one input: 640 padded samples hold four frames of 256, 128 apart.
const FRAMES: usize = (INPUT_SIZE + REFLECTED - FRAME_SIZE) / HOP_SIZE + 1;
/// Frequency bins per frame. The transform's kernel has twice as many
/// outputs: the real parts, then the imaginary parts.
const BINS: usize = FRAME_SIZE / 2 + 1;
/// Width of the LSTM's hidden and cell states.
const STATE_SIZE: usize = 128;

/// The LSTM's memory of the stream so far.
#[derive(Debug, Clone)]
pub(crate) struct State {
    hidden: Tensor<2>,
    cell: Tensor<2>,
}

impl State {
    pub(crate) fn zeros(device: &Device) -> Self {
        let zeros = || Tensor::<2>::zeros([1, STATE_SIZE], (device, DType::F32));
        Self {
            hidden: zeros(),
            cell: zeros(),
        }
    }
}

/// A layer as a matrix: an `[inputs, outputs]` weight and a `[1, outputs]` bias.
#[derive(Debug, Clone)]
struct Layer {
    weight: Tensor<2>,
    bias: Tensor<2>,
}

impl Layer {
    /// Each row of `rows` is one position's inputs; each row of the result its outputs.
    fn forward(&self, rows: Tensor<2>) -> Tensor<2> {
        rows.matmul(self.weight.clone()).add(self.bias.clone())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Network {
    device: Device,
    /// `[FRAME_SIZE, 2 * BINS]`: one frame in, its real then imaginary parts out.
    transform: Tensor<2>,
    /// The four encoder convolutions. Sequence lengths run 4, 4, 2, 1, 1.
    encoder1: Layer,
    encoder2: Layer,
    encoder3: Layer,
    encoder4: Layer,
    /// The LSTM cell's two products, from the encoder output and from the hidden state.
    gates_from_input: Tensor<2>,
    gates_from_hidden: Tensor<2>,
    gates_bias: Tensor<2>,
    decoder: Layer,
    zeros_bins: Tensor<2>,
    zeros_encoder1: Tensor<2>,
}

impl Network {
    /// Takes the weights out of the generated model, which is not needed afterwards.
    pub(crate) fn from_model(model: &Model, device: &Device) -> Self {
        let weights = Weights::of(model, device);
        let convolution = |name: &str, taps: Range<usize>| Layer {
            weight: kernel_matrix(weights.get(&format!("{name}.weight")), taps, device),
            bias: weights.get::<1>(&format!("{name}.bias")).unsqueeze_dim(0),
        };
        Self {
            device: device.clone(),
            transform: kernel_matrix(weights.get("conv1d1.weight"), 0..FRAME_SIZE, device),
            encoder1: convolution("conv1d2", 0..3),
            encoder2: convolution("conv1d3", 0..3),
            // Two positions in, one out, stride 2: the first tap only ever sees padding.
            encoder3: convolution("conv1d4", 1..3),
            // One position in, one out: only the middle tap sees it.
            encoder4: convolution("conv1d5", 1..2),
            // Burn stores a Linear weight as `[inputs, outputs]` already.
            gates_from_hidden: weights.get("linear1.weight"),
            gates_from_input: weights.get("linear2.weight"),
            gates_bias: (weights.get::<1>("linear1.bias") + weights.get::<1>("linear2.bias"))
                .unsqueeze_dim(0),
            decoder: convolution("conv1d6", 0..1),
            zeros_bins: Tensor::zeros([1, BINS], (device, DType::F32)),
            zeros_encoder1: Tensor::zeros([1, 128], (device, DType::F32)),
        }
    }

    /// Runs one window, `samples` being its context then the window itself.
    /// Returns the speech probability and the state to pass with the next window.
    pub(crate) fn forward(&self, samples: &[f32; INPUT_SIZE], state: &State) -> (f32, State) {
        // Short-time Fourier transform: one row per frame, then magnitudes.
        let spectrum = self.frames(samples).matmul(self.transform.clone());
        let real = spectrum.clone().slice(s![.., 0..BINS]);
        let imaginary = spectrum.slice(s![.., BINS..]);
        let magnitude = (real.clone() * real + imaginary.clone() * imaginary).sqrt();

        // Kernel 3, stride 1, padding 1 over four positions: each output row is
        // the rows before, at and after it, side by side.
        let padded = Tensor::cat(
            vec![self.zeros_bins.clone(), magnitude, self.zeros_bins.clone()],
            0,
        );
        let rows = Tensor::cat(
            vec![
                padded.clone().slice(s![0..FRAMES, ..]),
                padded.clone().slice(s![1..FRAMES + 1, ..]),
                padded.slice(s![2..FRAMES + 2, ..]),
            ],
            1,
        );
        let encoded = relu(self.encoder1.forward(rows));

        // Kernel 3, stride 2, padding 1 over four positions: two outputs, from
        // positions -1 to 1 and 1 to 3. Three rows in a row are already in the
        // kernel's order, so reshaping lays them side by side.
        let padded = Tensor::cat(vec![self.zeros_encoder1.clone(), encoded], 0);
        let rows = Tensor::cat(
            vec![
                padded.clone().slice(s![0..3, ..]).reshape([1, -1]),
                padded.slice(s![2..5, ..]).reshape([1, -1]),
            ],
            0,
        );
        let encoded = relu(self.encoder2.forward(rows));

        // From here on one position is left, so each layer is a single row.
        let encoded = relu(self.encoder3.forward(encoded.reshape([1, -1])));
        let encoded = relu(self.encoder4.forward(encoded));

        // The LSTM cell. Gate order is input, forget, candidate, output.
        let gates = encoded.matmul(self.gates_from_input.clone())
            + (state.hidden.clone()).matmul(self.gates_from_hidden.clone())
            + self.gates_bias.clone();
        let [input, forget, candidate, output]: [Tensor<2>; 4] =
            gates.split(STATE_SIZE, 1).try_into().expect("four gates");
        let cell = sigmoid(forget) * state.cell.clone() + sigmoid(input) * candidate.tanh();
        let hidden = sigmoid(output) * cell.clone().tanh();

        let probability = sigmoid(self.decoder.forward(relu(hidden.clone())))
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("the output is f32");
        (probability[0], State { hidden, cell })
    }

    /// The input, with its last samples mirrored past the end, cut into
    /// overlapping frames: `[FRAMES, FRAME_SIZE]`.
    fn frames(&self, samples: &[f32; INPUT_SIZE]) -> Tensor<2> {
        let mut padded = [0.0f32; INPUT_SIZE + REFLECTED];
        padded[..INPUT_SIZE].copy_from_slice(samples);
        for offset in 0..REFLECTED {
            // Mirrored about the last sample, which itself is not repeated.
            padded[INPUT_SIZE + offset] = samples[INPUT_SIZE - 2 - offset];
        }
        let mut frames = Vec::with_capacity(FRAMES * FRAME_SIZE);
        for frame in 0..FRAMES {
            frames.extend_from_slice(&padded[frame * HOP_SIZE..frame * HOP_SIZE + FRAME_SIZE]);
        }
        Tensor::from_data(
            TensorData::new(frames, [FRAMES, FRAME_SIZE]),
            (&self.device, DType::F32),
        )
    }
}

/// A convolution's `[outputs, channels, taps]` weight, with the taps in
/// `taps`, as the `[taps * channels, outputs]` matrix that multiplies input
/// rows holding the positions under the kernel side by side.
fn kernel_matrix(weight: Tensor<3>, taps: Range<usize>, device: &Device) -> Tensor<2> {
    let [outputs, channels, _] = weight.dims();
    let inputs = taps.len() * channels;
    let matrix = weight
        .slice(s![.., .., taps])
        .permute([2, 1, 0])
        .reshape([inputs, outputs]);
    // Rebuilt from its data so the matrix is stored in row order. Multiplying
    // by a transposed view instead makes every product several times slower.
    Tensor::from_data(matrix.into_data(), (device, DType::F32))
}

/// The generated model's tensors, by name.
struct Weights<'a> {
    tensors: Vec<burn_store::burn_pack::Tensor>,
    device: &'a Device,
}

impl<'a> Weights<'a> {
    fn of(model: &Model, device: &'a Device) -> Self {
        Self {
            tensors: model.collect(None, None, false),
            device,
        }
    }

    fn get<const D: usize>(&self, name: &str) -> Tensor<D> {
        let tensor = self
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("the generated model has no tensor named {name}"));
        let data = burn_store::bridge::to_data(tensor)
            .unwrap_or_else(|error| panic!("cannot read tensor {name}: {error}"));
        Tensor::from_data(data, (self.device, DType::F32))
    }
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use burn::tensor::Bytes;

    use super::*;
    use crate::{SAMPLE_RATE, WEIGHTS};

    /// The hand-written forward pass against the generated one, window by
    /// window over real speech, each carrying its own state. They differ only
    /// by rounding; the largest difference seen is 2e-6.
    #[test]
    fn matches_the_generated_forward_pass() {
        let device = Device::flex();
        let model = Model::from_bytes(Bytes::from_bytes_vec(WEIGHTS.to_vec()), &device);
        let network = Network::from_model(&model, &device);

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jfk.wav");
        let audio: Vec<f32> = hound::WavReader::open(path)
            .unwrap()
            .samples::<i16>()
            .map(|sample| sample.unwrap() as f32 / 32768.0)
            .collect();

        let mut state = State::zeros(&device);
        let mut generated_state = Tensor::<3>::zeros([2, 1, STATE_SIZE], (&device, DType::F32));
        let mut samples = [0.0f32; INPUT_SIZE];
        let mut windows = 0;
        for window in audio.as_chunks::<WINDOW_SIZE>().0 {
            samples.copy_within(WINDOW_SIZE.., 0);
            samples[CONTEXT_SIZE..].copy_from_slice(window);

            let probability;
            (probability, state) = network.forward(&samples, &state);

            let input = Tensor::<2>::from_data(
                TensorData::new(samples.to_vec(), [1, INPUT_SIZE]),
                (&device, DType::F32),
            );
            let output;
            (output, generated_state) = model.forward(input, generated_state, SAMPLE_RATE as i64);
            let generated = output.into_data().try_to_vec::<f32>().unwrap()[0];

            assert!(
                (probability - generated).abs() < 1e-5,
                "window {windows}: got {probability}, the generated model gives {generated}"
            );
            windows += 1;
        }
        assert!(windows > 300, "only {windows} windows were compared");
    }
}
