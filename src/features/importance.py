from typing import Any

import numpy as np


def compute_importance(utterances: list[dict[str, Any]]) -> list[float]:
    """Compute importance score (0-1) per utterance, normalized per episode."""
    raw_scores: list[float] = []

    for utt in utterances:
        prosody = utt.get("prosody", {})
        interaction = utt.get("interaction", {})

        energy = prosody.get("energy_normalized", 0.5)
        rate = prosody.get("speech_rate", 2.0)
        pauses = prosody.get("pause_count", 0)
        is_interruption = interaction.get("is_interruption", False)

        score = (
            energy * 0.35
            + min(rate / 5.0, 1.0) * 0.25
            + max(1.0 - pauses / 5.0, 0.0) * 0.15
            + (0.25 if is_interruption else 0.0)
        )
        raw_scores.append(score)

    if not raw_scores:
        return []

    arr = np.array(raw_scores)
    s_min, s_max = float(arr.min()), float(arr.max())
    if s_max > s_min:
        normalized = ((arr - s_min) / (s_max - s_min)).tolist()
    else:
        normalized = [0.5] * len(arr)

    return normalized
