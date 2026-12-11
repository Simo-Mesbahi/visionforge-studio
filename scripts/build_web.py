"""Reproducible static build: pinned model weights, same-origin WASM, no external runtime CDN."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visionforge.catalog import CATALOG, MODELS, fetch_model, model_path, verify  # noqa: E402


def build(offline=False):
    dest = ROOT / "dist"
    stage = ROOT / "build" / "web-stage"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(ROOT / "web", stage)
    models = stage / "models"
    models.mkdir()
    for model_id, spec in MODELS.items():
        if not spec["browser"]:
            continue
        path = model_path(model_id, ROOT / "models/weights")
        if not verify(path, spec):
            if offline:
                raise RuntimeError(f"Missing or mismatched offline weight {model_id}")
            for attempt in range(3):
                try:
                    fetch_model(model_id, ROOT / "models/weights")
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        shutil.copy2(path, models / spec["file"])
        print(f"Verified and copied {model_id}: {spec['bytes']:,} bytes")
    (models / "catalog.json").write_text(json.dumps(CATALOG, indent=2) + "\n")
    shutil.copy2(ROOT / "models/LICENSE-Apache-2.0.txt", models / "LICENSE-Apache-2.0.txt")
    vendor = stage / "vendor"
    vendor.mkdir()
    ort_dist = ROOT / "node_modules/onnxruntime-web/dist"
    for filename in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copy2(ort_dist / filename, vendor / filename)
    report = ROOT / "reports/benchmark.json"
    if report.exists():
        shutil.copy2(report, stage / "benchmark.json")
    (stage / ".nojekyll").touch()
    if dest.exists():
        shutil.rmtree(dest)
    stage.rename(dest)
    print(
        f"Built {dest}, total {sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()) / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Require preverified local artifacts")
    build(parser.parse_args().offline)
