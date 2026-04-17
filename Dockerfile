FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# System deps (stable layer)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Base Python deps (stable layer — librosa, numpy, scipy)
COPY builder/requirements-base.txt .
RUN pip install --no-cache-dir -r requirements-base.txt

# App Python deps (changes sometimes)
COPY builder/requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# Source code (changes often — LAST)
COPY src/ /app/src/

CMD ["python3", "-u", "/app/src/handler.py"]
