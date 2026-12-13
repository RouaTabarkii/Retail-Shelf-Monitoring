# Architecture

```mermaid
flowchart LR
  subgraph Données
    S3[(S3 - DVC)] --> P[prepare]
    I[data/incoming] --> F
  end
  subgraph Entraînement
    F[Flow Prefect] --> P --> T[train] --> E[evaluate] --> R[MLflow Registry]
    R -->|champion et mAP50 >= seuil| M[models/best.onnx]
  end
  subgraph Production
    U[React / nginx] --> A[FastAPI serve.py]
    M --> A
    A --> L[logs JSONL]
    A --> PR[Prometheus] --> G[Grafana]
  end
  L --> D[Evidently drift] --> F
  D --> A
  GH[GitHub Actions] -->|CI puis CD| REG[(GHCR)] --> A
```

## Choix
- `backend/serve.py` enveloppe `main.py` sans le modifier (modèles configurables, santé, métriques, logs).
- YOLO exporté en ONNX pour l'inférence ; détection des gaps par DBSCAN.
- Un modèle entraîné sur données synthétiques va dans un registre séparé (`-smoke`) et n'est jamais déployé.
- Alias MLflow : `staging` (dernier candidat), `champion` (gain mAP50 >= 0,005).
