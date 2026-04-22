"""
Detect whether music is playing in the background of a speech segment.

Used downstream by the LLM clean-transcript stage to flag intro / outro / ad
paragraphs and drop them from the readable output. Fast approximation — no
neural model, just HPSS + spectral flatness — because this runs per utterance
and we have hundreds per episode.

Heuristic:
    - HPSS splits the waveform into a harmonic (tonal) and percussive part.
      A pure speech segment is mostly harmonic energy in the 80-400 Hz band
      with low overall percussive content. Backing music adds broad-band
      harmonic content (chords, sustained pads) AND percussive content
      (kick, hi-hat).
    - Spectral flatness climbs when the spectrum is noise-like (music +
      speech layered); pure speech has sharper formant peaks and lower
      flatness.
    - Tonnetz variance catches harmonic progression (chord changes over the
      utterance) which speech doesn't produce.

Output: {"music_bg": bool, "music_confidence": float ∈ [0, 1]}.
"""
from __future__ import annotations

import numpy as np
import librosa
from numpy.typing import NDArray


def detect_music_background(y: NDArray[np.floating], sr: int) -> dict:
    # Too short (< 0.5 s) to get a reliable read — bias to False.
    if len(y) < sr // 2:
        return {"music_bg": False, "music_confidence": 0.0}

    try:
        # HPSS: harmonic = tonal content, percussive = transients (drums, snare).
        # Music contributes substantially to the percussive channel; speech has
        # transients too (plosives) but at much lower energy.
        y_harm, y_perc = librosa.effects.hpss(y)
        rms_full = float(np.mean(librosa.feature.rms(y=y)[0])) + 1e-8
        rms_perc = float(np.mean(librosa.feature.rms(y=y_perc)[0]))
        perc_ratio = rms_perc / rms_full  # ~0.15 speech, >0.3 music

        # Spectral flatness: 1.0 = white noise, 0.0 = pure tone. Music mixed
        # with speech sits around 0.15-0.35; clean speech stays under ~0.12.
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)[0]))

        # Tonnetz measures tonal-centroid variance — chord progressions move
        # around the tonnetz centroid. Over a 5-10s music bed this has high
        # std; over speech-only audio it's near zero because there's no
        # sustained pitch.
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
        tonnetz = librosa.feature.tonnetz(chroma=chroma, sr=sr)
        tonnetz_std = float(np.std(tonnetz))

        # Blend into a single 0..1 confidence.
        # Thresholds tuned on a handful of podcast intros vs monologue segments;
        # intentionally conservative (biased toward False) so we don't strip
        # real content.
        perc_score = max(0.0, min(1.0, (perc_ratio - 0.20) / 0.20))
        flat_score = max(0.0, min(1.0, (flatness - 0.12) / 0.18))
        tonn_score = max(0.0, min(1.0, (tonnetz_std - 0.05) / 0.15))

        confidence = round(
            0.4 * perc_score + 0.3 * flat_score + 0.3 * tonn_score, 3
        )
        return {
            "music_bg": confidence >= 0.5,
            "music_confidence": float(confidence),
        }
    except Exception:
        # Never fail the pipeline for one segment — just flag as unknown.
        return {"music_bg": False, "music_confidence": 0.0}
