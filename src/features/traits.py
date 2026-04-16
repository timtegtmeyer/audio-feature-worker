from typing import Any

import numpy as np


def derive_traits(utterances: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Derive heuristic speaker traits from aggregated prosody features."""
    by_speaker: dict[str, list[dict[str, Any]]] = {}

    for utt in utterances:
        speaker = utt["speaker"]
        prosody = utt.get("prosody")
        if not prosody:
            continue
        by_speaker.setdefault(speaker, []).append(prosody)

    traits: dict[str, dict[str, str]] = {}
    for speaker, prosodies in by_speaker.items():
        rates = [p["speech_rate"] for p in prosodies]
        pauses = [p["pause_count"] for p in prosodies]
        energies = [p.get("energy_normalized", 0.5) for p in prosodies]

        avg_pauses = float(np.mean(pauses)) if pauses else 0
        avg_energy = float(np.mean(energies)) if energies else 0.5
        energy_var = float(np.std(energies)) if len(energies) > 1 else 0
        avg_rate = float(np.mean(rates)) if rates else 0
        rate_std = float(np.std(rates)) if len(rates) > 1 else 0

        # Confidence: high if low pauses + stable speech rate
        confidence = "high" if avg_pauses < 1.5 and rate_std < 0.8 else ("medium" if avg_pauses < 3 else "low")

        # Assertiveness: high if high speech rate + high energy
        assertiveness = "high" if avg_rate > 3.0 and avg_energy > 0.6 else ("medium" if avg_rate > 2.0 else "low")

        # Engagement: high if high energy + variation
        engagement = "high" if avg_energy > 0.5 and energy_var > 0.15 else ("medium" if avg_energy > 0.3 else "low")

        traits[speaker] = {
            "confidence": confidence,
            "assertiveness": assertiveness,
            "engagement": engagement,
        }

    return traits
