from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionforge.api import create_app
from visionforge.catalog import MODELS, model_path, verify
from visionforge.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(os.getenv("VF_TEST_REAL") != "1", reason="Enable with VF_TEST_REAL=1"),
]


@pytest.mark.parametrize("model", list(MODELS))
def test_pretrained_model_detects_cat(model):
    assert verify(model_path(model), MODELS[model])
    output = Engine(threads=2).detect_bytes((ROOT / "web/samples/chelsea.jpg").read_bytes(), model_id=model)
    assert any(d["label"] == "cat" and d["confidence"] > 0.4 for d in output["detections"])
    assert output["timings_ms"]["inference"] > 0
    for result in output["detections"]:
        x1, y1, x2, y2 = result["box"]
        assert 0 <= x1 < x2 <= output["width"]
        assert 0 <= y1 < y2 <= output["height"]


def test_real_api_inference():
    with TestClient(create_app(api_key="local")) as c:
        assert c.get("/health/ready").status_code == 200
        r = c.post(
            "/v1/detect",
            headers={"x-api-key": "local"},
            files={"image": ("coffee.jpg", (ROOT / "web/samples/coffee.jpg").read_bytes(), "image/jpeg")},
            data={"model": "yolox-s"},
        )
        assert r.status_code == 200
        assert "cup" in [d["label"] for d in r.json()["detections"]]
