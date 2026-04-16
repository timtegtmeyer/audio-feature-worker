def compute_speech_rate(text: str, duration_sec: float) -> float:
    """Words per second."""
    if duration_sec <= 0:
        return 0.0
    word_count = len(text.split())
    return word_count / duration_sec
