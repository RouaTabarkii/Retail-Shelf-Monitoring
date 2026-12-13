#!/usr/bin/env bash
# Rollback manuel : deploy/rollback.sh <env> <tag> [--model]
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${3:-}" = "--model" ]; then
  [ -f models/previous.onnx ] && cp models/previous.onnx models/best.onnx
fi
deploy/deploy.sh "$1" "$2"
set -a; . "configs/$1.env"; set +a; export TAG="$2"
[ "${3:-}" = "--model" ] && docker compose -p "shelf-$1" -f docker-compose.prod.yaml restart backend || true
