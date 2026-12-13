"""Validation croisée K-fold (optionnelle : coûteuse, à lancer sur GPU).

python -m src.pipeline.cross_validate
"""

import json
import statistics

import yaml
from sklearn.model_selection import KFold
from ultralytics import YOLO

from src.pipeline.common import PROCESSED, ROOT, load_params


def main():
    params = load_params()
    cfg = params["train"]
    images = sorted((PROCESSED / "images").rglob("*.jpg"))
    folds = KFold(
        params["cross_validation"]["folds"],
        shuffle=True,
        random_state=params["data"]["seed"],
    )
    work = ROOT / "runs" / "cv"
    work.mkdir(parents=True, exist_ok=True)
    scores = []
    for k, (train_idx, val_idx) in enumerate(folds.split(images)):
        for name, idx in (("train", train_idx), ("val", val_idx)):
            (work / f"{name}{k}.txt").write_text("\n".join(str(images[i]) for i in idx))
        data = work / f"fold{k}.yaml"
        data.write_text(
            yaml.safe_dump(
                {
                    "train": str(work / f"train{k}.txt"),
                    "val": str(work / f"val{k}.txt"),
                    "names": {0: "object"},
                }
            )
        )
        model = YOLO(cfg["model"])
        model.train(
            data=str(data),
            epochs=cfg["epochs"],
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=cfg["device"],
            project=str(work),
            name=f"fold{k}",
            exist_ok=True,
        )
        scores.append(float(model.val(data=str(data)).box.map50))
    summary = {
        "mAP50_folds": scores,
        "mean": statistics.mean(scores),
        "std": statistics.pstdev(scores),
    }
    (ROOT / "metrics").mkdir(exist_ok=True)
    (ROOT / "metrics" / "cv.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
