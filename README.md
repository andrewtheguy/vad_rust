# vad_rust

Silero VAD 6.3 (16 kHz) on [Burn](https://burn.dev), with no ONNX Runtime, PyTorch or ONNX file needed to build or
run it.

The network is not written by hand. `src/model/silero_vad_16k.rs` is Burn code that
[`burn-onnx`](https://github.com/tracel-ai/burn-onnx) generated from the Silero ONNX model, and
`src/model/silero_vad_16k.bpk` holds its weights, which are embedded in the binary. Both are checked in.
`src/lib.rs` adds the streaming state the model leaves to the caller: the LSTM state and the 64 samples of context
carried between windows.

## Use

```rust
use vad_rust::{SileroVad, WINDOW_SIZE};

let mut vad = SileroVad::default();
for window in audio.chunks_exact(WINDOW_SIZE) {   // 512 samples = 32 ms
    let probability = vad.process(window)?;       // 0.0 to 1.0
}
```

- **Input:** 16 kHz mono `f32` samples in -1.0 to 1.0, in windows of exactly 512 samples.
- **`process_audio`:** takes a whole buffer and zero-pads the last window.
- **`reset`:** call it before an unrelated stream; the model is stateful.
- **Backend:** `SileroVad::default()` runs on Burn's CPU backend `flex`, whatever other Burn backends the build
  enables. For another one, enable that backend's feature on `burn` in your crate and pass its device to
  `SileroVad::new`; turn off this crate's default features to leave `flex` out.

Print the probability of every window of a WAV file:

```bash
cargo run --release --example probs -- tests/data/jfk.wav
```

## From Python

The API is shaped to sit behind a Python binding (PyO3) and replace the model object of the `silero-vad` package:

| `silero-vad` (Python) | `vad_rust` |
| --- | --- |
| `model(window, 16000).item()` | `process(&[f32]) -> Result<f32, VadError>` |
| `model.reset_states()` | `reset()` |
| 512 samples per window at 16 kHz | `WINDOW_SIZE`, `SAMPLE_RATE` |

- **No generics or lifetimes:** `SileroVad` is a plain struct, and it is `Send + Sync`, as a `#[pyclass]` requires.
- **No copy at the boundary:** `process` takes a borrowed slice, so a binding can lend it a float32 NumPy array
  without copying it first. `process` itself copies the 512 samples into the model's input tensor.
- **Errors:** `VadError` implements `std::error::Error`, so it maps to a Python exception such as `ValueError`.

This crate holds no binding itself.

## Model

The model is the 16 kHz one from the [`silero-vad`](https://github.com/snakers4/silero-vad) 6.3 Python package
(MIT license): its `silero_vad_16k_op15.onnx`, which is the 16 kHz half of `silero_vad.onnx` without the `If` node
that picks between 8 kHz and 16 kHz. 8 kHz is not supported.

The files under `src/model/` are that model converted to Burn, so they remain under Silero's license; its copyright
and permission notice is in [`LICENSE-silero-vad`](LICENSE-silero-vad).

To regenerate `src/model/` from an ONNX file, for example after a new Silero release:

```bash
cargo run --release --manifest-path convert/Cargo.toml -- path/to/silero_vad_16k_op15.onnx
```

`convert/` is a separate small crate, so `burn-onnx` is not a dependency of `vad_rust`.

## Tests

```bash
cargo test --release
```

`tests/reference.rs` compares every window of `tests/data/jfk.wav` with probabilities from the Python package's ONNX
model run with onnxruntime (`load_silero_vad(onnx=True)`); they agree to within 2e-6.

## Releases

`.github/workflows/release.yml` is started by hand. It tags `v<version in Cargo.toml>` and refuses a tag that exists,
so bump the version first. It opens a draft release, runs the tests on Linux x86-64, Linux arm64, macOS arm64 and
Windows x86-64, packages the crate, and publishes the release, with the `.crate` file attached, only after all of
them pass. A run from any branch but `main` makes a prerelease.

The macOS tests run on the organization's self-hosted `macvm` runner, whose runner group admits only this workflow as
it is on `main`. The workflow's `mac_runner` choice takes GitHub's `macos-latest` instead, for when that runner is
down and for a prerelease from another branch, which the group never serves.
