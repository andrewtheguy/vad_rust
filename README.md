# vad_rust

Silero VAD 6.3 (16 kHz) on [Burn](https://burn.dev), with no ONNX Runtime, PyTorch or ONNX file needed to build or
run it.

The model comes from the Silero ONNX file. `src/model/silero_vad_16k.rs` is Burn code that
[`burn-onnx`](https://github.com/tracel-ai/burn-onnx) generated from it, and `src/model/silero_vad_16k.bpk` holds
its weights, which are embedded in the binary. Both are checked in.

The detector uses those weights but not the generated `forward`: `src/network.rs` is a hand-written forward pass
for the same network, about twice as fast ([Speed](#speed)), and a test holds the two to the same output.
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

## Python

The same detector is a Python module, `vad_rust`, built with [PyO3](https://pyo3.rs) the way
[qwencandle](https://github.com/andrewtheguy/qwencandle) is: `src/python.rs` behind the `python` feature,
[maturin](https://www.maturin.rs) and `pyproject.toml` to build the wheel, and `vad_rust.pyi` for the types.

```python
import numpy as np
from vad_rust import SileroVad, WINDOW_SIZE

vad = SileroVad()
probability = vad.process(window)        # one 512-sample float32 array -> float
probabilities = vad.process_audio(audio) # a whole array -> float32 array, one value per window
vad.reset()                              # before an unrelated stream
```

- **Input:** one-dimensional, contiguous float32 NumPy arrays of 16 kHz mono audio in -1.0 to 1.0. Another dtype or
  shape is a `TypeError`; a window that is not 512 samples is a `ValueError`.
- **Threads:** the methods release the GIL while the model runs, so detectors in separate threads run in parallel.
  Calls on one detector run one at a time.
- **Ctrl-C:** `process_audio` checks for it about every 16 s of audio.
- **Runs on the CPU**, with the model embedded in the wheel: nothing to download, and no ONNX Runtime or PyTorch.

It stands in for the model object of the `silero-vad` package:

| `silero-vad` | `vad_rust` |
| --- | --- |
| `load_silero_vad(onnx=True)` | `SileroVad()` |
| `model(torch.from_numpy(window), 16000).item()` | `vad.process(window)` |
| `model.reset_states()` | `vad.reset()` |
| 512 samples per window at 16 kHz | `WINDOW_SIZE`, `SAMPLE_RATE` |

### Install

The wheels are attached to the [releases](https://github.com/andrewtheguy/vad_rust/releases), and installers take
them straight from a release; there is no separate package index, and `vad_rust` is not on PyPI. They are `abi3`
wheels for Python 3.9 and later:

| Platform | Wheel file |
| --- | --- |
| Linux x86-64 (glibc 2.34 or newer) | `vad_rust-VERSION-cp39-abi3-manylinux_2_34_x86_64.whl` |
| Linux arm64 (glibc 2.34 or newer) | `vad_rust-VERSION-cp39-abi3-manylinux_2_34_aarch64.whl` |
| macOS arm64 (11.0 or newer) | `vad_rust-VERSION-cp39-abi3-macosx_11_0_arm64.whl` |
| Windows x86-64 | `vad_rust-VERSION-cp39-abi3-win_amd64.whl` |

The Linux wheels need glibc 2.34 (Debian 12, Ubuntu 22.04, RHEL 9, or newer), because the Burn prerelease calls
`gettid`, which older glibc versions lack.

Install one by its URL, which names this repository and nothing else:

```bash
uv pip install https://github.com/andrewtheguy/vad_rust/releases/download/vVERSION/vad_rust-VERSION-cp39-abi3-macosx_11_0_arm64.whl
```

Do not install it by name with `--find-links` or `--extra-index-url`: those still ask PyPI for `vad-rust`, a name
this project does not hold there.

In a uv project, the release's assets page is a flat index that only `vad_rust` comes from, and the only place
`vad_rust` comes from, on every platform:

```toml
[project]
dependencies = ["vad_rust==VERSION"]

[[tool.uv.index]]
name = "vad-rust"
url = "https://github.com/andrewtheguy/vad_rust/releases/expanded_assets/vVERSION"
format = "flat"
explicit = true

[tool.uv.sources]
vad-rust = { index = "vad-rust" }
```

The version is in two places there, the dependency and the URL: change both to upgrade.

### Build from source

```bash
uv run pytest
```

builds the module into `.venv` and runs `tests/test_python.py`; it builds again when the Rust side changes. For a
wheel:

```bash
uvx maturin build --release --out dist
```

The release wheels for Linux are built by `scripts/build-linux-wheel.sh` inside a `quay.io/pypa/manylinux_2_34_*`
container.

## Speed

One window takes about 36 µs (about 880 times real time), roughly half of what the `silero-vad` package's ONNX model
takes on onnxruntime. Measured through Python, one window per call and one thread, on the same file:

| Per window | Apple M4 | AMD EPYC 9845 (x86-64 Linux, virtual machine) |
| --- | --- | --- |
| `vad_rust` | 35 µs | 38 µs |
| onnxruntime through the `silero-vad` package | 72 µs | 81 µs |
| onnxruntime called directly | 68 µs | 67 µs |

```bash
cargo run --release --example bench -- tests/data/jfk.wav
```

The detector does not call the generated model's `forward`. That code spends most of a window in six `Conv1d`
calls: the sequences are at most four positions long, so the convolution routine's fixed cost outweighs its
arithmetic, and it took about 70 µs per window on the M4 and 92 µs on the EPYC. `src/network.rs` runs the same
network with each convolution written as one matrix product, on weights taken from the generated model, and a test
there holds the two forward passes to the same output.

Burn's `simd` and `rayon` features, whole-program optimization and building for the machine's own CPU made no
difference, so none is turned on. Burn is pinned to the prerelease `0.23.0-pre.4`; with the matrix-product forward
pass that matters less than it did, since the same approach measured about 40 µs on Burn 0.22.1.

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

`convert/` is a separate small crate, so `burn-onnx` is not a dependency of `vad_rust`. It is on `burn-onnx` 0.22.0,
whose output is what is checked in; that code builds and runs unchanged on the Burn prerelease.

After regenerating, check `src/network.rs` against the new model: its layer sizes and tensor names are written out
by hand. `cargo test` fails if its output no longer matches the generated `forward`.

## Tests

```bash
cargo test --release
```

`tests/reference.rs` compares every window of `tests/data/jfk.wav` with probabilities from the Python package's ONNX
model run with onnxruntime (`load_silero_vad(onnx=True)`); they agree to within 2e-6.
A test in `src/network.rs` runs the detector's forward pass and the generated model's side by side over the same
file.

```bash
uv run pytest
```

`tests/test_python.py` checks the Python module against the same reference, along with its errors, `reset` and
threads.

## Releases

`.github/workflows/release.yml` is started by hand. It tags `v<version in Cargo.toml>` and refuses a tag that exists,
so bump the version first; the wheels take their version from `Cargo.toml` too. It opens a draft release and then:

- runs the Rust tests on Linux x86-64, Linux arm64, macOS arm64 and Windows x86-64;
- builds a wheel on each of the four (`build-wheels.yml`) and runs `tests/test_python.py` against it;
- packages the crate.

Only after all of that passes does it publish the release, with the `.crate` file and the four wheels attached. A run
from any branch but `main` makes a prerelease.

`build-wheels.yml` also runs on pull requests that change the Python side, and by hand, to check the wheels without
releasing.

The macOS tests and wheel run on the organization's self-hosted `macvm` runner, whose runner group admits only
`release.yml` and `build-wheels.yml` as they are on `main`. The `mac_runner` choice takes GitHub's `macos-latest`
instead, for when that runner is down and for a prerelease from another branch, which the group never serves.
