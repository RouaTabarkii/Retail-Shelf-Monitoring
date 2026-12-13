import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.monitoring.drift import FEATURES, analyse


def frame(mean, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(mean, 5, (200, len(FEATURES))), columns=FEATURES)


def test_drift_detected_on_shifted_data():
    assert analyse(frame(100, 0), frame(160, 1))["drift_detected"]


def test_no_drift_on_same_distribution():
    assert not analyse(frame(100, 0), frame(100, 0))["drift_detected"]


def test_promotion_requires_minimum_gain(monkeypatch):
    sys.path.append(str(Path(__file__).resolve().parents[2] / "mlflow"))
    import model_promotion

    client = MagicMock()
    client.get_registered_model.return_value.aliases = {"champion": "1"}
    client.get_model_version.side_effect = lambda name, v: MagicMock(run_id=v)
    scores = {"1": 0.90, "2": 0.902, "3": 0.93}
    client.get_run.side_effect = lambda rid: MagicMock(
        data=MagicMock(metrics={"metrics/mAP50": scores[rid]})
    )
    monkeypatch.setattr(model_promotion, "MlflowClient", lambda: client)

    assert not model_promotion.promote_if_better("m", "2")
    assert model_promotion.promote_if_better("m", "3")
