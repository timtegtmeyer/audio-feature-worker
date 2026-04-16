from typing import Any


def compute_interaction(utterances: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Compute overlap/interruption and response latency between consecutive utterances."""
    results: list[dict[str, Any] | None] = [None] * len(utterances)

    for i in range(1, len(utterances)):
        prev = utterances[i - 1]
        curr = utterances[i]

        # Only record interaction metrics when speaker changes
        if curr["speaker"] == prev["speaker"]:
            continue

        latency = curr["start"] - prev["end"]
        overlap = max(0.0, prev["end"] - curr["start"])
        is_interruption = overlap > 0.1

        results[i] = {
            "response_latency": round(latency, 3),
            "overlap_seconds": round(overlap, 3),
            "is_interruption": is_interruption,
        }

    return results
