"""Préparation reproductible des données -> data/processed (format YOLO)."""

import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.pipeline.common import PROCESSED, ROOT, load_params

IMG_EXT = {".jpg", ".jpeg", ".png"}


def clean_labels(text: str) -> list[str]:
    """Garde les lignes YOLO valides et ramène les coordonnées dans [0, 1]."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            x, y, w, h = (min(1.0, max(0.0, float(v))) for v in parts[1:])
        except ValueError:
            continue
        if w > 0 and h > 0:
            rows.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return rows


def make_synthetic(
    out: Path, split: str, count: int, rng: random.Random, size: int = 320
):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img = np.full((size, size, 3), 200, dtype=np.uint8)
        rows = []
        for y in (60, 160, 260):
            for x in range(30, size - 20, 48):
                if rng.random() < 0.15:  # trou dans le rayon
                    continue
                w, h = rng.randint(28, 40), rng.randint(50, 70)
                color = tuple(rng.randint(20, 180) for _ in range(3))
                cv2.rectangle(
                    img, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), color, -1
                )
                rows.append(
                    f"0 {x / size:.6f} {y / size:.6f} {w / size:.6f} {h / size:.6f}"
                )
        cv2.imwrite(str(out / "images" / split / f"{i:05d}.jpg"), img)
        (out / "labels" / split / f"{i:05d}.txt").write_text("\n".join(rows))


def copy_subset(
    src: Path, out: Path, split: str, limit: int, rng: random.Random
) -> int:
    images = sorted(
        p for p in (src / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT
    )
    rng.shuffle(images)
    if limit:
        images = images[:limit]
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    kept = 0
    for img in images:
        label = src / "labels" / split / f"{img.stem}.txt"
        if (
            not label.exists() or cv2.imread(str(img)) is None
        ):  # image/label manquant ou corrompu
            continue
        shutil.copy(img, out / "images" / split / img.name)
        (out / "labels" / split / label.name).write_text(
            "\n".join(clean_labels(label.read_text()))
        )
        kept += 1
    return kept


def prepare(cfg: dict, out: Path = PROCESSED) -> Path:
    rng = random.Random(cfg["seed"])
    shutil.rmtree(out, ignore_errors=True)
    for split, key in (("train", "max_train"), ("val", "max_val")):
        if cfg["source"] == "synthetic":
            make_synthetic(out, split, cfg[key] or 50, rng)
        else:
            source = Path(cfg["source"])
            source = source if source.is_absolute() else ROOT / source
            if copy_subset(source, out, split, cfg[key], rng) == 0:
                raise RuntimeError(f"Aucune image valide dans {source} ({split})")
    data = {
        "path": str(out),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "object"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data))
    return out


if __name__ == "__main__":
    prepare(load_params()["data"])
