import yaml
import pandas as pd
import mlflow
import subprocess
from pathlib import Path
from mlflow import MlflowClient
from ultralytics import YOLO
from model_promotion import promote_if_better


mlflow.set_tracking_uri("http://localhost:5000")
experiment = mlflow.set_experiment("Retail-shelf-Monitoring")

client = MlflowClient()

repo = "C:/Users/LENOVO/Retail-Shelf-Monitoring"

freeze11 = repo + "/runs/freeze11"
baseline = repo + "/runs/baseline"
yolov11 = repo + "/runs/yolov11"


models = ["freeze11", "baseline", "yolov11"]
model_path = [freeze11, baseline, yolov11]

# alias de chaque modèle dans le registre
aliases = {"freeze11": "low", "baseline": "production", "yolov11": "champion"}


columns_to_keep = [
    "epoch",
    "train/box_loss",
    "train/cls_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
]

columns_to_log = [
    "train/box_loss",
    "train/cls_loss",
    "metrics/precision",
    "metrics/recall",
    "metrics/mAP50",
    "metrics/mAP50-95",
    "val/box_loss",
    "val/cls_loss",
]


class YOLOModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        results = self.model.predict(model_input)
        return results


def already_logged(name):
    # True si une run terminée porte déjà ce nom (évite les doublons)
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.run_name = '{name}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    return len(runs) > 0


def run_dirs(run):

    if already_logged(Path(run).name):
        print(f"[skip] {Path(run).name} : déjà loguée")
        return

    Yaml_file = run + "/args.yaml"
    result_file = run + "/results.csv"
    result_png = run + "/results.png"

    artifacts = {
        result_png: "plots",
        Yaml_file: "config",
        result_file: "config",
    }

    with open(Yaml_file, "r") as file:
        var = yaml.safe_load(file)
    results = pd.read_csv(result_file)

    results = results[columns_to_keep]

    results = results.rename(
        columns={
            "metrics/precision(B)": "metrics/precision",
            "metrics/recall(B)": "metrics/recall",
            "metrics/mAP50(B)": "metrics/mAP50",
            "metrics/mAP50-95(B)": "metrics/mAP50-95",
        }
    )

    r_name = Path(run)
    with mlflow.start_run(
        run_name=r_name.name,
    ):
        mlflow.log_params(var)

        # DÉPLACÉ : les tags de données sont maintenant DANS le run
        mlflow.set_tags(
            {
                "dataset": "SKU-110k",
                "dataset_source": "Kaggle",
                "dataset_split": "train complet",
                "dataset_size": "8185",
            }
        )

        for index, row in results.iterrows():
            step = int(row["epoch"])
            metrics = {}

            for column in columns_to_log:
                metrics[column] = float(row[column])
            mlflow.log_metrics(metrics, step=step)

        for file_path, folder in artifacts.items():
            mlflow.log_artifact(
                file_path, artifact_path=folder
            )  # the artifact_path y9lk esm l var li bch ytsajel bih l artifact f mlflow

        mlflow.log_artifact(repo + "/requirements.txt")

        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo)
            .decode()
            .strip()
        )
        mlflow.set_tag("git_commit", commit)
        if Path(repo, "dvc.lock").exists():
            mlflow.log_artifact(repo + "/dvc.lock")

        info = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=YOLOModel(),
            artifacts={"weights": f"{run}/weights/best.pt"},
        )

    # Après le with : seulement des appels via "client", qui désignent le modèle explicitement
    model = r_name.name
    version = mlflow.register_model(model_uri=info.model_uri, name="retail-shelf-yolo")
    client.set_registered_model_alias(
        "retail-shelf-yolo", aliases[model], version.version
    )
    client.set_model_version_tag(
        "retail-shelf-yolo", version.version, "dataset", "SKU-110k"
    )

    promote_if_better(name="retail-shelf-yolo", candidate_version=version.version)


for path in model_path:
    run_dirs(path)
