# Démo live (10 min)
Préparer avant : images Docker construites, `models/` rempli, venv-mlops actif.

| Min | Étape | Commande / écran |
|---|---|---|
| 0-1 | Contexte et architecture | slides |
| 1-2 | Pile complète | `docker compose -f docker-compose.yaml -f docker-compose.mlops.yaml up -d` |
| 2-4 | Ingestion et entraînement | `prefect server start`, `PREFECT_API_URL=http://127.0.0.1:4200/api python flows/pipeline_flow.py --force` |
| 4-5 | Tracking et registry | MLflow :5000 |
| 5-6 | CI/CD | onglet Actions |
| 6-7 | Prédiction | interface :3000 |
| 7-9 | Monitoring | `python scripts/send_traffic.py data/samples --n 40`, `python -m src.monitoring.drift --set-reference`, même envoi avec `--dark`, `python -m src.monitoring.drift`, Grafana :3001 |
| 9-10 | Rollback et questions | `deploy/rollback.sh` |

Le drift compare les 500 dernières requêtes : avant la démo, vider `logs/predictions.jsonl`, et pour un effet net envoyer plus d'images sombres que d'images normales (`--n 200 --dark`).
Lancer `mlflow/mlflow_tracking.py` avant la démo pour inscrire les trois modèles Kaggle au registre.
