#!/usr/bin/env bash
# Usage : REGISTRY=ghcr.io/user/repo deploy/deploy.sh <staging|prod> <tag>
# Vérifie /health ; en cas d'échec, revient automatiquement au tag précédent.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${1:?environnement}"; export TAG="${2:?tag}"
: "${REGISTRY:?REGISTRY non défini}"
set -a; . "configs/$ENV.env"; set +a
mkdir -p .deploy "$LOGS_DIR"
STATE=".deploy/$ENV.tag"
PREVIOUS="$(cat "$STATE" 2>/dev/null || true)"

up() { docker compose -p "shelf-$ENV" -f docker-compose.prod.yaml up -d --pull always; }
healthy() {
  for _ in $(seq 1 30); do
    curl -fsS "http://localhost:$BACKEND_PORT/health" >/dev/null 2>&1 && return 0
    sleep 3
  done
  return 1
}

if up && healthy; then
  echo "$TAG" > "$STATE"; echo "Déploiement $ENV OK ($TAG)"
else
  echo "Échec du déploiement $ENV ($TAG)" >&2
  if [ -n "$PREVIOUS" ]; then
    export TAG="$PREVIOUS"; up; healthy && echo "Rollback vers $PREVIOUS OK" >&2
  fi
  exit 1
fi
