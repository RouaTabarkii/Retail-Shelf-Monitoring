# Guide de déploiement

## 1. Git et branches
`main` (production) et `dev` ; une branche `feature/*` par tâche, fusion par pull request.

## 2. Secrets GitHub
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`
(clés Learner Lab temporaires : à renouveler à chaque session, sinon `dvc pull` échoue).

## 3. Environnements
Créer `staging` et `prod` dans Settings > Environments ; sur `prod`, ajouter un relecteur obligatoire.

| Env | API | Interface | Config |
|---|---|---|---|
| dev | 8000 | 3000 | configs/dev.env |
| staging | 8100 | 3100 | configs/staging.env |
| prod | 8000 | 3000 | configs/prod.env |

dev et prod partagent les ports : arrêter la pile dev avant de déployer prod sur la même machine.
staging et prod lisent le même dossier `models/`.

## 4. Runner
Ajouter un runner auto-hébergé (Settings > Actions > Runners) avec Docker, Compose, DVC, curl, bash.
Sous Windows, l'installer dans WSL.

## 5. Déploiement
Push sur `main` -> CI -> images GHCR (tag = SHA) -> staging -> validation -> prod.

Manuel : `REGISTRY=ghcr.io/<user>/<repo> deploy/deploy.sh staging <sha>`

Registry local : ajouter `--profile registry up -d registry` à la commande compose (port 5001).

## 6. Rollback
- Automatique : si `/health` échoue, retour au tag précédent.
- Manuel : `deploy/rollback.sh prod <sha>` (ajouter `--model` pour restaurer `previous.onnx`).

Après un réentraînement CT qui déploie un nouveau modèle, redémarrer le backend : `docker compose -p shelf-prod -f docker-compose.prod.yaml restart backend` (variables de configs/prod.env, REGISTRY et TAG exportées).
