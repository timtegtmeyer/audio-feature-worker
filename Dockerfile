FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# System deps (stable layer)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 wget curl && \
    rm -rf /var/lib/apt/lists/*

# Base Python deps (stable layer — torch, librosa)
COPY builder/requirements-base.txt .
RUN pip install --no-cache-dir -r requirements-base.txt

# App Python deps (changes sometimes)
COPY builder/requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# Source code (changes often — LAST)
COPY src/ /app/src/

CMD ["python3", "-u", "/app/src/handler.py"]
