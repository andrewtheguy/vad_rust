//! Checks the Burn model against the Python `silero-vad` 6.3 ONNX model.
//!
//! `tests/data/jfk_probs.txt` holds one probability per 512-sample window of
//! `tests/data/jfk.wav`, from `load_silero_vad(onnx=True)` run with onnxruntime.

use vad_rust::{SileroVad, VadError, WINDOW_SIZE};

/// Largest difference seen is 2e-6; anything near this bound means the model changed.
const TOLERANCE: f32 = 1e-4;

fn jfk_audio() -> Vec<f32> {
    let mut reader = hound::WavReader::open("tests/data/jfk.wav").unwrap();
    reader
        .samples::<i16>()
        .map(|sample| sample.unwrap() as f32 / 32768.0)
        .collect()
}

fn reference_probabilities() -> Vec<f32> {
    std::fs::read_to_string("tests/data/jfk_probs.txt")
        .unwrap()
        .lines()
        .map(|line| line.parse().unwrap())
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() < TOLERANCE,
            "window {index}: got {a}, reference {e}"
        );
    }
}

#[test]
fn matches_python_reference() {
    let mut vad = SileroVad::default();
    let probabilities = vad.process_audio(&jfk_audio());
    assert_close(&probabilities, &reference_probabilities());
}

#[test]
fn reset_starts_a_new_stream() {
    let audio = jfk_audio();
    let expected = reference_probabilities();
    let mut vad = SileroVad::default();
    vad.process_audio(&audio);
    vad.reset();
    assert_close(&vad.process_audio(&audio), &expected);
}

#[test]
fn rejects_a_window_of_the_wrong_size() {
    let mut vad = SileroVad::default();
    assert_eq!(
        vad.process(&[0.0; WINDOW_SIZE - 1]),
        Err(VadError::InvalidWindowSize {
            expected: WINDOW_SIZE,
            found: WINDOW_SIZE - 1,
        })
    );
}

/// A Python binding (PyO3 `#[pyclass]`) needs the detector to be `Send + Sync`.
#[test]
fn is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SileroVad>();
}
