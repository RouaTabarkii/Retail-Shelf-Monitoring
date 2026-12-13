"""Test du vrai modèle : ignoré si ultralytics ou les poids sont absents."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "runs/baseline/weights/best.onnx"
SAMPLE = ROOT / "data/samples/1.jpg"


def _real_ultralytics() -> bool:
    try:
        return importlib.util.find_spec("ultralytics") is not None
    except ValueError:  # module simulé par conftest
        return False


@pytest.mark.skipif(
    not (_real_ultralytics() and WEIGHTS.exists() and SAMPLE.exists()),
    reason="ultralytics, poids ou image absents",
)
def test_baseline_detects_products():
    from ultralytics import YOLO

    result = YOLO(str(WEIGHTS), task="detect")(
        str(SAMPLE), conf=0.25, max_det=1000, verbose=False
    )
    assert len(result[0].boxes) > 50
