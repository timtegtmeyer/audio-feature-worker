from typing import Any


def detect_pauses(phrases: list[dict[str, Any]], min_pause_sec: float = 0.3) -> dict[str, Any]:
    """Detect pauses > min_pause_sec between consecutive phrases within an utterance."""
    pauses: list[float] = []
    for i in range(1, len(phrases)):
        gap = phrases[i]["start"] - phrases[i - 1]["end"]
        if gap >= min_pause_sec:
            pauses.append(gap)

    return {
        "pause_count": len(pauses),
        "avg_pause_duration": sum(pauses) / len(pauses) if pauses else 0.0,
        "total_pause_duration": sum(pauses),
    }
