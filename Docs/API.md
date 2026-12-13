# API
Swagger : `/docs` — schéma exporté : `Docs/openapi.json`.

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/predict` | multipart `file` (image) -> produits, gaps, personnes |
| GET | `/health` | état, nom du modèle, version |
| GET | `/metrics` | métriques Prometheus |

    curl -F "file=@data/samples/1.jpg" http://localhost:8000/predict

Réponse : `filename, num_boxes, gap_detected, gaps[], etageres{}, personnes[], gaps_ignores, image_height, image_width`.
Erreur 400 : fichier non image ou corrompu.
