# Audio Analysis — podQuery RunPod Worker

> Per-utterance prosody, interaction, and importance scoring on RunPod Serverless (CPU).

## Purpose

Extracts audio features from podcast episodes at the utterance level: speech rate, pause detection, energy/loudness, interaction patterns (overlaps, interruptions, response latency), derived speaker traits (confidence, assertiveness, engagement), and composite importance scores. Feeds into LLM enrichment for more accurate delivery/interaction evaluation.

## Docker Image

| Registry | Image |
|----------|-------|
| GHCR | `ghcr.io/timtegtmeyer/audio-feature-worker` |

## RunPod Endpoint Setup

### 1. Create Serverless Endpoint

- Go to [RunPod Serverless](https://www.runpod.io/console/serverless)
- Click **New Endpoint**

### 2. Configuration

| Setting | Value |
|---------|-------|
| **Container Image** | `ghcr.io/timtegtmeyer/audio-feature-worker@sha256:<digest>` |
| **Container Disk** | 15 GB |
| **GPU Type** | CPU (no GPU needed — pure signal processing) |
| **Min Workers** | 0 |
| **Max Workers** | 2 |
| **Idle Timeout** | 5s |
| **Flash Boot** | Enabled |

### 3. Environment Variables

No environment variables required.

### 4. Test the Endpoint

```bash
curl -X POST "https://api.runpod.ai/v2/<endpoint-id>/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": {"debug": true}}'
```

## Building

### Local Build (recommended)

```bash
make build    # builds, pushes to GHCR, captures digest, tags
make digest   # shows digest for RunPod endpoint config
```

## Input Schema

```json
{
  "audio_url": "https://cdn.example.com/episode.mp3",
  "utterances": [
    {
      "speaker": "SPEAKER_00",
      "start": 5.2,
      "end": 18.7,
      "text": "...",
      "phrases": [
        {"seq": 1, "text": "...", "start": 5.2, "end": 8.1}
      ]
    }
  ],
  "duration_seconds": 3600
}
```

## Output Schema

```json
{
  "utterances": [
    {
      "speaker": "SPEAKER_00",
      "start": 5.2,
      "end": 18.7,
      "text": "...",
      "prosody": {
        "speech_rate": 3.12,
        "pause_count": 2,
        "avg_pause_duration": 0.45,
        "energy_normalized": 0.72,
        "energy_level": "high",
        "speaking_style": "dynamic"
      },
      "interaction": {
        "response_latency": 0.312,
        "overlap_seconds": 0.0,
        "is_interruption": false
      },
      "speaker_traits": {
        "confidence": "high",
        "assertiveness": "medium",
        "engagement": "high"
      },
      "importance_score": 0.82
    }
  ],
  "episode_stats": {
    "total_utterances": 142,
    "enriched_utterances": 138,
    "avg_speech_rate": 2.84
  }
}
```

## Stack

- **librosa** — RMS energy computation
- **torchaudio** — audio loading
- **numpy/scipy** — signal processing
- No ML models — pure signal processing
