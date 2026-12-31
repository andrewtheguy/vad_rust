//! Prints the speech probability of every 32 ms window of a 16 kHz mono WAV file.
//!
//! ```text
//! cargo run --release --example probs -- path/to/audio.wav
//! ```
//!
//! One line per window: start time in seconds, then the probability.

use std::time::Instant;

use vad_rust::{SAMPLE_RATE, SileroVad, WINDOW_SIZE};

fn read_wav(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate as usize != SAMPLE_RATE {
        return Err(format!(
            "{path}: expected {SAMPLE_RATE} Hz mono, found {} Hz with {} channel(s)",
            spec.sample_rate, spec.channels
        )
        .into());
    }
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| value as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok(samples)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: probs <16 kHz mono WAV file>")?;
    let audio = read_wav(&path)?;

    let mut vad = SileroVad::default();
    let started = Instant::now();
    let probabilities = vad.process_audio(&audio);
    let elapsed = started.elapsed().as_secs_f64();

    for (index, probability) in probabilities.iter().enumerate() {
        let start = (index * WINDOW_SIZE) as f64 / SAMPLE_RATE as f64;
        println!("{start:.3}\t{probability:.6}");
    }

    let seconds = audio.len() as f64 / SAMPLE_RATE as f64;
    let speech = probabilities.iter().filter(|p| **p > 0.5).count();
    eprintln!(
        "{} windows, {speech} above 0.5; {seconds:.1} s of audio in {elapsed:.2} s ({:.0}x real time)",
        probabilities.len(),
        seconds / elapsed
    );
    Ok(())
}
