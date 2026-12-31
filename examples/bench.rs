//! Times the detector on a 16 kHz mono 16-bit WAV file, one window at a time.
//!
//!     cargo run --release --example bench -- tests/data/jfk.wav

use std::time::Instant;

use vad_rust::{SAMPLE_RATE, SileroVad, WINDOW_SIZE};

fn main() {
    let path = std::env::args().nth(1).expect("usage: bench <wav file>");
    let audio: Vec<f32> = hound::WavReader::open(&path)
        .expect("a readable WAV file")
        .samples::<i16>()
        .map(|sample| sample.expect("16-bit samples") as f32 / 32768.0)
        .collect();
    let windows = audio.as_chunks::<WINDOW_SIZE>().0;

    let mut vad = SileroVad::default();
    // Warm up: the first calls pay for one-time setup.
    for window in windows.iter().take(50) {
        vad.process(window).unwrap();
    }
    vad.reset();

    let rounds = (20_000 / windows.len()).max(1);
    let start = Instant::now();
    let mut sum = 0.0f64;
    for _ in 0..rounds {
        for window in windows {
            sum += f64::from(vad.process(window).unwrap());
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let count = rounds * windows.len();
    let per_window = elapsed / count as f64;
    let window_seconds = WINDOW_SIZE as f64 / SAMPLE_RATE as f64;
    println!(
        "{count} windows: {:.1} us per window, {:.0}x real time (mean probability {:.4})",
        per_window * 1e6,
        window_seconds / per_window,
        sum / count as f64
    );
}
