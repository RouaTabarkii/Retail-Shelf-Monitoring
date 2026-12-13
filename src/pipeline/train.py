"""Entraînement paramétré par params.yaml -> models/candidate/{best.pt,best.onnx}."""

import shutil

from ultralytics import YOLO

from src.pipeline.common import CANDIDATE, PROCESSED, ROOT, load_params


def main():
    params = load_params()
    cfg = params["train"]
    model = YOLO(cfg["model"])
    model.train(
        data=str(PROCESSED / "data.yaml"),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=cfg["device"],
        freeze=cfg["freeze"] or None,
        seed=params["data"]["seed"],
        deterministic=True,
        project=str(ROOT / "runs" / "pipeline"),
        name="train",
        exist_ok=True,
    )
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    best = CANDIDATE / "best.pt"
    shutil.copy(model.trainer.best, best)
    YOLO(str(best)).export(format="onnx", imgsz=cfg["imgsz"], opset=17, simplify=True)


if __name__ == "__main__":
    main()
