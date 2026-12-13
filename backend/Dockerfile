# Image d'inférence optimisée : multi-stage, torch CPU, utilisateur non-root
FROM python:3.13-slim AS builder
ENV PIP_NO_CACHE_DIR=1
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

FROM python:3.13-slim
# Bibliothèques système requises par opencv (dépendance d'ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /venv /venv
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 LOG_DIR=/app/data/logs YOLO_CONFIG_DIR=/tmp/ultralytics
WORKDIR /srv/app
COPY serve.py .
COPY app ./app
RUN useradd -m appuser && mkdir -p /app/data /app/models && chown -R appuser /app /srv/app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
