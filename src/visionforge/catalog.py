"""Pinned artifacts, bounded downloads, and verified local model files."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

CATALOG_PATH = Path(os.getenv("VF_CATALOG", str(Path(__file__).parent / "data/catalog.json")))
CATALOG = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
MODELS = {m["id"]: m for m in CATALOG["models"]}
CLASSES = tuple(CATALOG["classes"])
COCO_IDS = tuple(CATALOG["coco_category_ids"])
DEFAULT_MODEL = CATALOG["default_model"]


class ModelError(RuntimeError):
    """An artifact is missing, corrupted or incompatible."""


def weights_dir() -> Path:
    return Path(os.getenv("VF_WEIGHTS_DIR", str(Path.cwd() / "models" / "weights")))


def model_spec(model_id: str) -> dict:
    try:
        return MODELS[model_id]
    except KeyError as exc:
        raise ModelError(f"Unknown model: {model_id}") from exc


def model_path(model_id: str, directory: Path | None = None) -> Path:
    return (directory or weights_dir()) / model_spec(model_id)["file"]


def verify(path: Path, spec: dict) -> bool:
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == spec["sha256"]


def fetch_model(model_id: str, directory: Path | None = None) -> Path:
    spec = model_spec(model_id)
    target = model_path(model_id, directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    if verify(target, spec):
        return target
    url = spec["url"]
    if urlparse(url).scheme != "https" or urlparse(url).hostname != "media.githubusercontent.com":
        raise ModelError("Model artifact source is not on the publisher allowlist")
    temp: Path | None = None
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "VisionForge-Studio/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            if urlparse(response.geturl()).scheme != "https":
                raise ModelError("Artifact download redirected to an insecure scheme")
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as out:
                temp = Path(out.name)
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > spec["bytes"]:
                        raise ModelError("Artifact exceeds pinned length")
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        if not verify(temp, spec):
            raise ModelError(f"Integrity verification failed: {model_id}")
        temp.chmod(0o644)
        os.replace(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return target
