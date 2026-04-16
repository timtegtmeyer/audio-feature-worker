import librosa
import numpy as np
from numpy.typing import NDArray


def compute_energy(y: NDArray[np.floating], sr: int) -> float:
    """RMS energy of audio segment (single scalar)."""
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    return float(np.mean(rms))
