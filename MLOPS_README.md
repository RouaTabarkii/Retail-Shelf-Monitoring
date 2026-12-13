# Partie MLOps — Retail Shelf Monitoring

Complète le `README.md` d'origine, qui reste inchangé.

## Prérequis
Python 3.13, Node 22, Docker + Compose, Git, identifiants AWS (remote DVC S3).

## Deux environnements Python (obligatoire)
| Venv | Fichier | Usage |
|---|---|---|
| `.venv` | `requirements.txt` + `prometheus-client` | API |
| `.venv-mlops` | `requirements-mlops.txt` | pipeline, MLflow, Prefect, drift |

Prefect et la version de FastAPI de `requirements.txt` sont incompatibles.

## Une seule commande
    docker compose -f docker-compose.yaml -f docker-compose.mlops.yaml up -d --build

Avant : `deploy/fetch_model.sh` (Git Bash sous Windows) pour remplir `models/`.

| Service | URL |
|---|---|
| Interface | http://localhost:3000 |
| API / Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus (alertes) | http://localhost:9090/alerts |
| Grafana (admin / admin) | http://localhost:3001 |

## Pipeline
    python -m venv .venv-mlops && source .venv-mlops/bin/activate
    pip install -r requirements-mlops.txt
    dvc repro                              # prepare -> train -> evaluate
    python -m src.pipeline.register        # MLflow Model Registry (MLflow doit tourner)
    python flows/pipeline_flow.py --force  # tout via Prefect

`params.yaml` utilise par défaut `source: synthetic` (2 époques) : cela valide la chaîne,
pas la qualité du modèle. Pour un vrai entraînement, mettre le chemin du dataset,
`epochs: 50`, `imgsz: 640`, `batch: 16`, `device: 0`.

Sans Python local : `docker build -f Dockerfile.train -t shelf-train .`

## Tests
    pip install -r requirements-test.txt
    ruff check . && pytest

## Documentation
Dossier `Docs/` : ARCHITECTURE, DEPLOIEMENT, API, MONITORING_REPORT, DEMO, slides.
