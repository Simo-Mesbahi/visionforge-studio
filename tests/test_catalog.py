from __future__ import annotations

import hashlib
import io

import pytest

from visionforge import catalog
from visionforge.catalog import CATALOG, CLASSES, COCO_IDS, MODELS, ModelError


def test_registry_consistency():
    assert len(CLASSES) == len(set(CLASSES)) == len(COCO_IDS) == 80
    assert len(MODELS) == 3
    assert CATALOG["default_model"] in MODELS
    for key, spec in MODELS.items():
        assert key == spec["id"]
        assert spec["license"] == "Apache-2.0"
        assert len(spec["sha256"]) == 64
        assert CATALOG["upstream_commit"] in spec["url"]
        assert spec["file"].endswith(".onnx")
        assert spec["bytes"] > 1_000_000


def fake_artifact(monkeypatch, body=b"verified"):
    spec = {
        "id": "unit",
        "file": "unit.onnx",
        "url": "https://media.githubusercontent.com/example/unit.onnx",
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    monkeypatch.setitem(MODELS, "unit", spec)
    return spec


class FakeResponse(io.BytesIO):
    def geturl(self):
        return "https://media.githubusercontent.com/example/unit.onnx"


def test_artifact_fetch_and_verified_cache(monkeypatch, tmp_path):
    spec = fake_artifact(monkeypatch)
    monkeypatch.setattr(catalog.urllib.request, "urlopen", lambda *a, **kw: FakeResponse(b"verified"))
    path = catalog.fetch_model("unit", tmp_path)
    assert catalog.verify(path, spec)
    monkeypatch.setattr(
        catalog.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("must use verified cache")
    )
    assert catalog.fetch_model("unit", tmp_path) == path


def test_artifact_integrity_failure_is_atomic(monkeypatch, tmp_path):
    fake_artifact(monkeypatch)
    target = tmp_path / "unit.onnx"
    target.write_bytes(b"previous")
    monkeypatch.setattr(catalog.urllib.request, "urlopen", lambda *a, **kw: FakeResponse(b"tampered"))
    with pytest.raises(ModelError):
        catalog.fetch_model("unit", tmp_path)
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.glob("*.partial")) == []


def test_unlisted_model_rejected():
    with pytest.raises(ModelError):
        catalog.model_spec("../bad")
