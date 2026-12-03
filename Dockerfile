FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# System libraries required by OpenCV, MediaPipe Tasks, and PyAV/WebRTC
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libegl1 \
    libgles2 \
    ffmpeg \
    curl \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/workspace

WORKDIR /home/user/workspace/SignBridgeAI

# Install CPU PyTorch wheels + lightweight runtime Python dependencies
COPY --chown=user:user requirements-cloud.txt .
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-cloud.txt

# Copy application code, configs, MediaPipe tasks, Phase 2 weights & logs
COPY --chown=user:user . .

# Ensure Phase 1 production checkpoint (29 MB) is present even if excluded during non-LFS Space push
ARG WEIGHTS_BASE_URL=https://github.com/deadlyinvasion101/SignBridgeAI/raw/main
RUN mkdir -p checkpoints/phase2_alphabet/canonical_v2 logs \
 && if [ ! -f checkpoints/best.pt ]; then \
        echo "Downloading Phase 1 checkpoint from $WEIGHTS_BASE_URL ..." \
        && curl -fL "$WEIGHTS_BASE_URL/checkpoints/best.pt" -o checkpoints/best.pt; \
    fi

EXPOSE 7860

CMD ["streamlit", "run", "app/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
