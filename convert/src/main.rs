//! Converts the 16 kHz Silero VAD ONNX model into the Burn code and weights
//! that `vad_rust` checks in under `src/model/`.
//!
//! ```text
//! cargo run --release --manifest-path convert/Cargo.toml -- path/to/silero_vad_16k_op15.onnx
//! ```

use std::path::{Path, PathBuf};

use burn_onnx::{LoadStrategy, ModelGen};

/// File stem of the checked-in model, whatever the ONNX file is called.
const OUTPUT_STEM: &str = "silero_vad_16k";

fn main() {
    let input = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: convert <silero_vad_16k_op15.onnx>"),
    );
    let stem = input.file_stem().expect("input has a file name");

    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scratch = crate_dir.join("target/generated");
    let model_dir = crate_dir.join("../src/model");

    // `Bytes` generates only `Model::from_bytes`, so the code holds no path to
    // the weights and can be checked in as it is; `src/lib.rs` embeds them.
    ModelGen::new()
        .input(input.to_str().expect("input path is UTF-8"))
        .out_dir(scratch.to_str().expect("output path is UTF-8"))
        .load_strategy(LoadStrategy::Bytes)
        .run_from_cli();

    std::fs::create_dir_all(&model_dir).expect("create src/model");
    for extension in ["rs", "bpk"] {
        let from = scratch.join(stem).with_extension(extension);
        let to = model_dir.join(OUTPUT_STEM).with_extension(extension);
        std::fs::copy(&from, &to)
            .unwrap_or_else(|e| panic!("copy {} to {}: {e}", from.display(), to.display()));
        println!("wrote {}", to.display());
    }
}
