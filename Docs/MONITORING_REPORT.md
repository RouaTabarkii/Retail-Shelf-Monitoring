# Rapport de performance et de monitoring

## Performance (époque 50, extraite de runs/*/results.csv)
| Run | Modèle | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| baseline | yolo26n | 0.904 | 0.845 | 0.905 | 0.552 |
| freeze11 | yolo26n (freeze 11) | 0.875 | 0.788 | 0.859 | 0.500 |
| yolov11 | yolo11n | 0.900 | 0.843 | 0.907 | 0.554 |

`yolov11` a la meilleure mAP50 ; son avance sur `baseline` est inférieure au gain minimal de promotion (0,005).

## Monitoring en place
| Signal | Source | Alerte |
|---|---|---|
| Disponibilité | Prometheus `up` | ApiDown (1 min) |
| Erreurs 5xx | shelf_requests_total | > 5 % sur 5 min |
| Latence p95 | shelf_latency_seconds | > 2 s |
| Data / prediction drift | Evidently (luminosité, contraste, netteté, produits, gaps) | >= 50 % des variables |

Sans labels en production, la mAP ne peut pas être mesurée en continu : le drift et les erreurs servent d'indicateurs.

## Résultats en production
À compléter après la démo : latence p95, taux d'erreur, part de drift (`logs/drift_report.html`).

## Réentraînement et mise à jour
1. `python -m src.monitoring.drift` (code 2 = drift).
2. Annoter les nouvelles images, les déposer avec leurs `.txt` dans `data/incoming`.
3. `python flows/pipeline_flow.py --force`, puis `dvc add` du dataset mis à jour.
4. Le modèle n'est déployé que s'il devient champion et atteint mAP50 >= 0,85.
5. Redémarrer l'API : `docker compose restart backend`.
