"""
RunPod serverless handler for per-utterance audio feature extraction.

Extracts prosody (speech rate, pauses, energy), interaction patterns
(overlaps, interruptions, response latency), derived speaker traits,
and composite importance scores from podcast audio.

Expected input:
    {
        "audio_url": "https://cdn.example.com/episode.mp3",
        "utterances": [...],
        "duration_seconds": 3600
    }

    Debug mode:
    { "debug": true }
"""
import os
import sys
import tempfile
import logging
from typing import Any

import requests
import numpy as np
import librosa

import runpod

sys.path.insert(0, os.path.dirname(__file__))

from features.speech_rate import compute_speech_rate
from features.pauses import detect_pauses
from features.energy import compute_energy
from features.interaction import compute_interaction
from features.traits import derive_traits
from features.importance import compute_importance
from features.music import detect_music_background

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("audio-feature-worker")

SAMPLE_RATE = 16000


def handler(job: dict) -> dict:
    input_data: dict[str, Any] = job.get("input", {})

    if input_data.get("debug"):
        return {"status": "ok", "worker": "audio-feature-worker"}

    audio_url: str = input_data["audio_url"]
    utterances: list[dict[str, Any]] = input_data["utterances"]
    duration_seconds: float = input_data.get("duration_seconds", 0)

    log.info("Processing %d utterances from %s (%.0fs)", len(utterances), audio_url[:80], duration_seconds)

    # Download audio to temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    try:
        resp = requests.get(audio_url, timeout=300)
        resp.raise_for_status()
        tmp.write(resp.content)
        tmp.flush()
        audio_path = tmp.name
    finally:
        tmp.close()

    # Load full audio (mono, 16kHz)
    y_full, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    log.info("Audio loaded: %.1fs at %d Hz", len(y_full) / sr, sr)

    enriched_utterances: list[dict[str, Any]] = []
    feature_data: list[dict[str, Any]] = []  # for episode-level normalization

    for utt in utterances:
        start: float = utt["start"]
        end: float = utt["end"]
        text: str = utt.get("text", "")
        phrases: list[dict[str, Any]] = utt.get("phrases", [])

        # Extract audio segment
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        y_seg = y_full[start_sample:end_sample]

        seg_duration = end - start

        if len(y_seg) < sr * 0.1:  # skip segments < 100ms
            enriched_utterances.append(utt)
            continue

        # 1. Speech rate
        speech_rate = compute_speech_rate(text, seg_duration)

        # 2. Pauses
        pauses = detect_pauses(phrases)

        # 3. Energy
        energy_raw = compute_energy(y_seg, sr)

        # 3b. Music-in-background detection — used by LLM clean stage
        # to flag intro / outro / ad paragraphs.
        music_bg = detect_music_background(y_seg, sr)

        idx = len(enriched_utterances)
        feature_data.append({
            "idx": idx,
            "speech_rate": speech_rate,
            "energy_raw": energy_raw,
            "pause_count": pauses["pause_count"],
        })

        enriched_utt: dict[str, Any] = {
            **utt,
            "prosody": {
                "speech_rate": round(speech_rate, 2),
                "pause_count": pauses["pause_count"],
                "avg_pause_duration": round(pauses["avg_pause_duration"], 3),
                "energy_raw": round(energy_raw, 4),
            },
            "music_bg": bool(music_bg["music_bg"]),
            "music_confidence": float(music_bg["music_confidence"]),
        }
        enriched_utterances.append(enriched_utt)

    # Episode-level normalization for energy
    if feature_data:
        energies = [f["energy_raw"] for f in feature_data]
        e_min, e_max = min(energies), max(energies)
        e_range = e_max - e_min if e_max > e_min else 1.0

        for feat in feature_data:
            idx = feat["idx"]
            utt = enriched_utterances[idx]
            prosody = utt.get("prosody")
            if not prosody:
                continue

            norm_energy = (feat["energy_raw"] - e_min) / e_range

            if norm_energy < 0.33:
                energy_level = "low"
            elif norm_energy < 0.66:
                energy_level = "medium"
            else:
                energy_level = "high"

            sr_val = feat["speech_rate"]
            style = "calm"
            if sr_val > 3.5 and energy_level == "high":
                style = "intense"
            elif sr_val > 2.5 or energy_level != "low":
                style = "dynamic"

            prosody["energy_level"] = energy_level
            prosody["speaking_style"] = style
            prosody["energy_normalized"] = round(norm_energy, 3)

    # 4. Interaction features
    interactions = compute_interaction(enriched_utterances)
    for i, inter in enumerate(interactions):
        if inter:
            enriched_utterances[i]["interaction"] = inter

    # 5. Speaker traits
    traits_by_speaker = derive_traits(enriched_utterances)
    for utt in enriched_utterances:
        speaker = utt["speaker"]
        if speaker in traits_by_speaker:
            utt["speaker_traits"] = traits_by_speaker[speaker]

    # 6. Importance scores
    importance_scores = compute_importance(enriched_utterances)
    for i, score in enumerate(importance_scores):
        enriched_utterances[i]["importance_score"] = round(score, 3)

    # Cleanup
    os.unlink(audio_path)

    enriched_count = len(feature_data)
    avg_rate = float(np.mean([f["speech_rate"] for f in feature_data])) if feature_data else 0

    log.info("Done: %d/%d utterances enriched, avg speech rate %.2f wps", enriched_count, len(utterances), avg_rate)

    return {
        "utterances": enriched_utterances,
        "episode_stats": {
            "total_utterances": len(enriched_utterances),
            "enriched_utterances": enriched_count,
            "avg_speech_rate": round(avg_rate, 2),
        },
    }


runpod.serverless.start({"handler": handler})
