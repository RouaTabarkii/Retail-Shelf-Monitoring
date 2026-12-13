"""Enregistre le candidat dans le Model Registry MLflow (staging -> champion)."""

import json
import os
import shutil
import sys

import mlflow
from mlflow import MlflowClient
from src.pipeline.common import CANDIDATE, EVAL_FILE, ROOT, load_params

sys.path.append(str(ROOT / "mlflow"))  # réutilise la règle de promotion existante
from model_promotion import promote_if_better  # noqa: E402


def register() -> dict:
    params = load_params()
    synthetic = params["data"]["source"] == "synthetic"
    # Un modèle entraîné sur données synthétiques ne doit jamais concurrencer le vrai
    name = "retail-shelf-yolo-smoke" if synthetic else "retail-shelf-yolo"
    metrics = json.loads(EVAL_FILE.read_text())

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("Retail-shelf-Monitoring-pipeline")
    client = MlflowClient()

    with mlflow.start_run(run_name="pipeline") as run:
        mlflow.log_params({**params["train"], "data_source": params["data"]["source"]})
        mlflow.log_metrics({f"metrics/{k}": v for k, v in metrics.items()})
        for f in ("best.pt", "best.onnx"):
            mlflow.log_artifact(str(CANDIDATE / f), artifact_path="weights")
        source = f"{run.info.artifact_uri}/weights"

    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name)
    version = client.create_model_version(
        name, source=source, run_id=run.info.run_id
    ).version
    client.set_registered_model_alias(name, "staging", version)
    promoted = promote_if_better(name, version)

    deployed = False
    if promoted and not synthetic and metrics["mAP50"] >= params["gates"]["min_map50"]:
        target = ROOT / "models" / "best.onnx"
        if target.exists():
            shutil.copy(target, target.with_name("previous.onnx"))  # pour le rollback
        shutil.copy(CANDIDATE / "best.onnx", target)
        deployed = True

    result = {
        "model": name,
        "version": version,
        "promoted": promoted,
        "deployed": deployed,
    }
    print(result)
    return result


if __name__ == "__main__":
    register()
