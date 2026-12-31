"""Tests of the Python module, run against an installed wheel.

The reference probabilities are the same ones tests/reference.rs checks the
Rust API against: the Python `silero-vad` 6.3 ONNX model run with onnxruntime.
"""

import threading
import wave
from pathlib import Path

import numpy as np
import pytest

import vad_rust
from vad_rust import SileroVad

DATA = Path(__file__).parent / "data"
# Largest difference seen is 2e-6; anything near this bound means the model changed.
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def audio() -> np.ndarray:
    with wave.open(str(DATA / "jfk.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def reference() -> np.ndarray:
    return np.loadtxt(DATA / "jfk_probs.txt", dtype=np.float32)


def test_constants():
    assert vad_rust.SAMPLE_RATE == 16000
    assert vad_rust.WINDOW_SIZE == 512
    assert vad_rust.CONTEXT_SIZE == 64


def test_process_audio_matches_the_reference(audio, reference):
    probabilities = SileroVad().process_audio(audio)
    assert probabilities.dtype == np.float32
    assert probabilities.shape == reference.shape
    assert np.abs(probabilities - reference).max() < TOLERANCE


def test_process_matches_process_audio(audio):
    whole = len(audio) // vad_rust.WINDOW_SIZE
    vad = SileroVad()
    one_by_one = [
        vad.process(window)
        for window in audio[: whole * vad_rust.WINDOW_SIZE].reshape(whole, vad_rust.WINDOW_SIZE)
    ]
    assert isinstance(one_by_one[0], float)
    expected = SileroVad().process_audio(audio)[:whole]
    assert np.array_equal(np.array(one_by_one, dtype=np.float32), expected)


def test_process_audio_continues_the_stream(audio):
    # Longer than one internal step of process_audio, and cut at a window
    # boundary, so two calls must give what one call gives.
    long = np.tile(audio, 3)
    cut = 100 * vad_rust.WINDOW_SIZE
    vad = SileroVad()
    in_two = np.concatenate([vad.process_audio(long[:cut]), vad.process_audio(long[cut:])])
    assert np.array_equal(in_two, SileroVad().process_audio(long))


def test_reset_starts_a_new_stream(audio):
    vad = SileroVad()
    first = vad.process_audio(audio)
    assert not np.array_equal(vad.process_audio(audio), first)
    vad.reset()
    assert np.array_equal(vad.process_audio(audio), first)


def test_empty_audio_gives_no_windows():
    probabilities = SileroVad().process_audio(np.zeros(0, dtype=np.float32))
    assert probabilities.shape == (0,)


def test_a_window_of_the_wrong_size_is_a_value_error():
    with pytest.raises(ValueError, match="513 samples, expected 512"):
        SileroVad().process(np.zeros(513, dtype=np.float32))


def test_other_dtypes_and_shapes_are_type_errors(audio):
    vad = SileroVad()
    with pytest.raises(TypeError):
        vad.process(np.zeros(512, dtype=np.float64))
    with pytest.raises(TypeError):
        vad.process_audio(audio.astype(np.int16))
    with pytest.raises(TypeError):
        vad.process_audio(np.zeros((2, 512), dtype=np.float32))
    with pytest.raises(TypeError):
        vad.process([0.0] * 512)


def test_a_strided_array_is_refused(audio):
    with pytest.raises(Exception, match="not contiguous"):
        SileroVad().process_audio(audio[::2])


def test_detectors_run_in_parallel_threads(audio):
    expected = SileroVad().process_audio(audio)
    results = [None] * 4

    def run(index):
        results[index] = SileroVad().process_audio(audio)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(results))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        assert np.array_equal(result, expected)


def test_calls_on_one_detector_do_not_interleave(audio):
    # Long enough for several internal steps of process_audio: a second call
    # must wait for the whole first one, not slip in between two steps.
    long = np.tile(audio, 10)
    alone = SileroVad()
    in_order = [alone.process_audio(long), alone.process_audio(long)]

    shared = SileroVad()
    results = [None] * 2

    def run(index):
        results[index] = shared.process_audio(long)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(results))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not np.array_equal(results[0], in_order[0]):
        results.reverse()
    assert np.array_equal(results[0], in_order[0])
    assert np.array_equal(results[1], in_order[1])
