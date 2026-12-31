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
    )
    .canonicalize()
    .expect("input file exists");
    let file_name = input.file_name().expect("input has a file name");

    // burn-onnx writes the input path, as given, into the generated code's
    // first line. Convert from the input's own folder, so that line names only
    // the file and no folder of this machine gets checked in.
    std::env::set_current_dir(input.parent().expect("input has a parent folder"))
        .expect("enter the input's folder");

    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scratch = crate_dir.join("target/generated");
    let model_dir = crate_dir.join("../src/model");

    // Start from an empty folder, so a file left by an earlier run can never
    // be mistaken for this run's output.
    if scratch.exists() {
        std::fs::remove_dir_all(&scratch).expect("clear target/generated");
    }

    // `Bytes` generates only `Model::from_bytes`, so the code holds no path to
    // the weights and can be checked in as it is; `src/lib.rs` embeds them.
    ModelGen::new()
        .input(file_name.to_str().expect("input file name is UTF-8"))
        .out_dir(scratch.to_str().expect("output path is UTF-8"))
        .load_strategy(LoadStrategy::Bytes)
        .run_from_cli();

    std::fs::create_dir_all(&model_dir).expect("create src/model");
    for extension in ["rs", "bpk"] {
        // burn-onnx names its output after the whole input file name and swaps
        // only the last extension: `silero.v6.onnx` gives `silero.v6.rs`.
        let from = scratch.join(file_name).with_extension(extension);
        let to = model_dir.join(OUTPUT_STEM).with_extension(extension);
        std::fs::copy(&from, &to)
            .unwrap_or_else(|e| panic!("copy {} to {}: {e}", from.display(), to.display()));
        println!("wrote {}", to.display());
    }
}
