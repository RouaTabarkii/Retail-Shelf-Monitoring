import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import serve


class Tensor:
    def __init__(self, data):
        self.data = np.array(data, dtype=np.float32).reshape(-1, 4)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class FakeYOLO:
    """Deux produits éloignés sur la même étagère (= 1 gap), aucune personne."""

    def __init__(self, path):
        self.path = path

    def __call__(self, image, **kwargs):
        boxes = (
            []
            if kwargs.get("classes") == [0]
            else [[0, 10, 50, 100], [300, 10, 350, 100]]
        )
        result = type("R", (), {})()
        result.boxes = type("B", (), {"xyxy": Tensor(boxes)})()
        return [result]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(serve.main, "YOLO", FakeYOLO)
    monkeypatch.setattr(serve, "LOG_DIR", tmp_path)
    with TestClient(serve.app) as c:
        c.log_dir = tmp_path
        yield c


def jpeg():
    return cv2.imencode(".jpg", np.full((200, 400, 3), 120, np.uint8))[1].tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"]


def test_predict_payload_latency_and_log(client):
    start = time.perf_counter()
    response = client.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
    assert time.perf_counter() - start < 2
    body = response.json()
    assert response.status_code == 200
    assert body["num_boxes"] == 2 and body["gap_detected"] and len(body["gaps"]) == 1
    log = json.loads(
        (client.log_dir / "predictions.jsonl").read_text().splitlines()[-1]
    )
    assert log["num_gaps"] == 1 and "brightness" in log


@pytest.mark.parametrize(
    "name,data,mime",
    [("a.txt", b"x", "text/plain"), ("a.jpg", b"corrompu", "image/jpeg")],
)
def test_predict_rejects_bad_input(client, name, data, mime):
    assert (
        client.post("/predict", files={"file": (name, data, mime)}).status_code == 400
    )


def test_metrics_and_openapi(client):
    client.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
    assert "shelf_requests_total" in client.get("/metrics").text
    assert "/predict" in client.get("/openapi.json").json()["paths"]
