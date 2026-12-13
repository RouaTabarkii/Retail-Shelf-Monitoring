"""Évaluation du modèle candidat -> metrics/eval.json."""

import json

from ultralytics import YOLO

from src.pipeline.common import CANDIDATE, EVAL_FILE, PROCESSED, ROOT, load_params


def main():
    params = load_params()
    result = YOLO(str(CANDIDATE / "best.pt")).val(
        data=str(PROCESSED / "data.yaml"),
        imgsz=params["train"]["imgsz"],
        conf=params["evaluate"]["conf"],
        device=params["train"]["device"],
        project=str(ROOT / "runs" / "pipeline"),
        name="val",
        exist_ok=True,
    )
    metrics = {
        "precision": float(result.box.mp),
        "recall": float(result.box.mr),
        "mAP50": float(result.box.map50),
        "mAP50-95": float(result.box.map),
    }
    EVAL_FILE.parent.mkdir(exist_ok=True)
    EVAL_FILE.write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
