"""Point d'entrée de production : réutilise backend/app/main.py SANS le modifier.

Ajoute : chemins de modèles configurables, /health, /metrics (Prometheus),
logging structuré JSON des prédictions et des erreurs.

Lancement local : uvicorn backend.serve:app --port 8000
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

if __package__:  # lancé depuis la racine du dépôt (backend.serve)
    from backend.app import main
else:  # dans l'image Docker (contexte = backend/)
    from app import main

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _default_model() -> str:
    for candidate in (
        ROOT / "models" / "best.onnx",
        ROOT / "runs/baseline/weights/best.onnx",
    ):
        if candidate.exists():
            return str(candidate)
    return str(ROOT / "models" / "best.onnx")


def _default_person_model() -> str:
    local = HERE / "app" / "yolo11n.pt"
    return str(local) if local.exists() else "yolo11n.pt"


# main.py lit ces variables au démarrage de l'application (lifespan)
main.MODEL_PATH = os.getenv("MODEL_PATH") or _default_model()
main.PERSON_MODEL_PATH = os.getenv("PERSON_MODEL_PATH") or _default_person_model()

LOG_DIR = Path(os.getenv("LOG_DIR", str(ROOT / "logs")))

REQUESTS = Counter("shelf_requests_total", "Requêtes /predict", ["status"])
LATENCY = Histogram(
    "shelf_latency_seconds",
    "Latence de /predict",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
GAPS = Counter("shelf_gaps_total", "Gaps détectés")
PRODUCTS = Gauge("shelf_products_last", "Produits détectés sur la dernière image")
DRIFT_SHARE = Gauge(
    "shelf_drift_share", "Part des variables en drift (dernier rapport)"
)
DRIFT_DETECTED = Gauge("shelf_drift_detected", "1 si drift détecté")


def log_event(event: dict) -> None:
    """Une ligne JSON par événement, sur stdout et dans logs/predictions.jsonl."""
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
    line = json.dumps(event, ensure_ascii=False)
    logging.getLogger("uvicorn.error").info(line)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "predictions.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as exc:  # un disque plein ne doit pas faire échouer la prédiction
        logging.getLogger("uvicorn.error").warning("log non écrit : %s", exc)


def image_stats(data: bytes) -> dict:
    """Caractéristiques simples de l'image, utilisées pour le data drift."""
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    return {
        "brightness": float(img.mean()),
        "contrast": float(img.std()),
        "sharpness": float(cv2.Laplacian(img, cv2.CV_64F).var()),
    }


app = main.app

# Origines supplémentaires autorisées (main.py n'autorise que localhost:5173)
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
    )

# On remplace la route /predict par une version instrumentée qui appelle l'originale
app.router.routes = [
    r for r in app.router.routes if getattr(r, "path", None) != "/predict"
]


@app.post("/predict", summary="Détecter les produits et les gaps d'une image de rayon")
async def predict(request: Request, file: UploadFile = File(...)):
    data = await file.read()
    await file.seek(0)
    request_id = uuid.uuid4().hex
    start = time.perf_counter()
    try:
        result = await main.predict(request, file)
    except Exception as exc:
        status = getattr(exc, "status_code", 500)
        REQUESTS.labels(status=str(status)).inc()
        log_event(
            {
                "level": "ERROR",
                "request_id": request_id,
                "status": status,
                "error": str(exc),
            }
        )
        raise

    latency = time.perf_counter() - start
    REQUESTS.labels(status="200").inc()
    LATENCY.observe(latency)
    GAPS.inc(len(result["gaps"]))
    PRODUCTS.set(result["num_boxes"])
    log_event(
        {
            "level": "INFO",
            "request_id": request_id,
            "status": 200,
            "latency_ms": round(latency * 1000, 2),
            "model": Path(main.MODEL_PATH).name,
            "num_boxes": result["num_boxes"],
            "num_gaps": len(result["gaps"]),
            "num_persons": len(result["personnes"]),
            "width": result["image_width"],
            "height": result["image_height"],
            **image_stats(data),
        }
    )
    return result


@app.get("/health", summary="État du service")
async def health(request: Request):
    return {
        "status": "ok",
        "model": Path(main.MODEL_PATH).name,
        "model_loaded": hasattr(request.app.state, "model"),
        "version": os.getenv("APP_VERSION", "dev"),
    }


@app.get("/metrics", include_in_schema=False)
async def metrics():
    status_file = LOG_DIR / "drift_status.json"
    if status_file.exists():
        try:
            status = json.loads(status_file.read_text())
            DRIFT_SHARE.set(status["drift_share"])
            DRIFT_DETECTED.set(int(status["drift_detected"]))
        except (ValueError, KeyError):
            pass
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
