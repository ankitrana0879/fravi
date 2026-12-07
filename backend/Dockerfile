FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
ENV VITE_API_BASE_URL=""
RUN npm run build

FROM python:3.12-slim

ARG INSTALL_CLIP=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend:/app \
    FRAVI_STORAGE_DIR=/app/storage \
    FRAVI_LIGHTWEIGHT_MODE=1 \
    FRAVI_MAX_DURATION_SECONDS=60.0 \
    FRAVI_MAX_FRAMES_PER_VIDEO=28 \
    FRAVI_FFMPEG_THREADS=1 \
    FRAVI_MAX_CONCURRENT_FFMPEG=1 \
    FRAVI_QUEUE_WORKERS=1 \
    OMP_NUM_THREADS=1 \
    OPENCV_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install \
      "fastapi>=0.135.0" \
      "uvicorn[standard]==0.32.1" \
      "python-multipart>=0.0.12" \
      "pydantic>=2.9.0,<3.0.0" \
      "numpy>=2.0.0" \
      "opencv-python-headless>=4.10.0" \
      "mediapipe>=1.0.0" \
      "pillow>=10.0.0" \
      "httpx>=0.27.0"

RUN if [ "$INSTALL_CLIP" = "1" ]; then \
      pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.6.0" "open-clip-torch>=3.0.0"; \
    fi

COPY backend /app/backend
COPY services /app/services
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

RUN mkdir -p /app/storage/uploads /app/storage/jobs /app/storage/frames /app/storage/albums

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
