"""Silero VAD 6.3 (16 kHz) on Burn.

Audio is 16 kHz mono float32 in -1.0 to 1.0, as one-dimensional contiguous
NumPy arrays. The model is embedded: nothing is downloaded, and it runs on the
CPU.
"""

import numpy as np
import numpy.typing as npt

SAMPLE_RATE: int
"""The only sample rate the model accepts: 16000."""
WINDOW_SIZE: int
"""Samples per window: 512, which is 32 ms."""
CONTEXT_SIZE: int
"""Samples of each window the detector feeds in again ahead of the next: 64."""

class SileroVad:
    """Streaming detector for one audio stream.

    The model is stateful: use one detector per stream, and call `reset`
    before an unrelated one. Methods release the GIL while the model runs;
    calls from several threads on one detector run one at a time.
    """

    def __init__(self) -> None: ...
    def process(self, window: npt.NDArray[np.float32]) -> float:
        """Speech probability (0.0 to 1.0) of the next window of the stream.

        `window` must hold exactly `WINDOW_SIZE` samples, else `ValueError`.
        """

    def process_audio(self, audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """One probability per window of `audio`, continuing the stream.

        A last window shorter than `WINDOW_SIZE` is padded with zeros. The
        array is copied first, so writing to it during the call changes nothing.
        """

    def reset(self) -> None:
        """Forgets everything heard so far."""
