#!/usr/bin/env bash
# Récupère les poids via DVC et remplit models/ (sans écraser un modèle déjà promu)
set -euo pipefail
cd "$(dirname "$0")/.."
dvc pull runs/baseline/weights/best.onnx.dvc backend/app/yolo11n.pt.dvc
[ -f models/best.onnx ] || cp runs/baseline/weights/best.onnx models/best.onnx
