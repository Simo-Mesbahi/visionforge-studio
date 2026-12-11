"""Artifact management, offline inference, benchmark, and COCO CLI."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import ImageDraw

from .catalog import DEFAULT_MODEL, MODELS, fetch_model, model_path, verify
from .engine import Engine
from .processing import MAX_IMAGE_BYTES, decode_image


def read_bounded(path: Path) -> bytes:
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds 12 MiB: {path.name}")
    return path.read_bytes()


def emit(value, path: Path | None = None):
    text = json.dumps(value, indent=2, allow_nan=False)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {path}")
    else:
        print(text)


def benchmark(paths, models, runs=5, warmup=2, threads=2):
    engine = Engine(threads=threads)
    comparisons = []
    for model in models:
        samples = []
        for path in paths:
            with decode_image(read_bounded(path)) as image:
                for _ in range(warmup):
                    engine.detect(image, model_id=model)
                times, inference_times = [], []
                for _ in range(runs):
                    result = engine.detect(image, model_id=model)
                    times.append(result["timings_ms"]["total"])
                    inference_times.append(result["timings_ms"]["inference"])
                samples.append(
                    {
                        "file": path.name,
                        "detections": result["detections"],
                        "total_ms": times,
                        "inference_ms": inference_times,
                    }
                )
        times = [x for item in samples for x in item["total_ms"]]
        inference = [x for item in samples for x in item["inference_ms"]]
        comparisons.append(
            {
                "model": model,
                "artifact_bytes": MODELS[model]["bytes"],
                "artifact_sha256": MODELS[model]["sha256"],
                "samples": samples,
                "total_p50_ms": round(float(np.percentile(times, 50)), 3),
                "total_p95_ms": round(float(np.percentile(times, 95)), 3),
                "inference_p50_ms": round(float(np.percentile(inference, 50)), 3),
                "inference_p95_ms": round(float(np.percentile(inference, 95)), 3),
            }
        )
    return {
        "schema_version": 1,
        "method": "Warm in-process inference; excludes image decoding, model loading and network.",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "threads": threads,
        "provider": engine.provider,
        "warmup_per_image": warmup,
        "runs_per_image": runs,
        "image_count": len(paths),
        "comparisons": comparisons,
    }


def main():
    p = argparse.ArgumentParser(prog="visionforge")
    sub = p.add_subparsers(dest="command", required=True)
    models = sub.add_parser("models", help="List or download verified artifacts")
    models_sub = models.add_subparsers(dest="action", required=True)
    models_sub.add_parser("list")
    fetch = models_sub.add_parser("fetch")
    fetch.add_argument("ids", nargs="*", choices=list(MODELS))
    fetch.add_argument("--all", action="store_true")
    fetch.add_argument("--directory", type=Path, default=None)
    detect = sub.add_parser("detect")
    detect.add_argument("image", type=Path)
    detect.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    detect.add_argument("--confidence", type=float, default=None)
    detect.add_argument("--iou", type=float, default=None)
    detect.add_argument("--json", type=Path)
    detect.add_argument("--annotated", type=Path)
    bench = sub.add_parser("benchmark")
    bench.add_argument("images", nargs="+", type=Path)
    bench.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    bench.add_argument("--runs", type=int, default=5)
    bench.add_argument("--warmup", type=int, default=2)
    bench.add_argument("--threads", type=int, default=2)
    bench.add_argument("--output", type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    ev.add_argument("--annotations", type=Path, required=True)
    ev.add_argument("--images", type=Path, required=True)
    ev.add_argument("--limit", type=int, default=0, help="0 = all annotated images")
    ev.add_argument("--confidence", type=float, default=0.01)
    ev.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "models":
        if args.action == "list":
            emit(
                [
                    {"id": mid, "bytes": spec["bytes"], "verified": verify(model_path(mid), spec)}
                    for mid, spec in MODELS.items()
                ]
            )
        else:
            for mid in list(MODELS) if args.all else (args.ids or [DEFAULT_MODEL]):
                print(f"Verified {mid}: {fetch_model(mid, args.directory)}")
    elif args.command == "detect":
        with decode_image(read_bounded(args.image)) as im:
            engine = Engine()
            result = engine.detect(im, model_id=args.model, confidence=args.confidence, iou=args.iou)
            if args.annotated:
                im = im.copy()
                draw = ImageDraw.Draw(im)
                for det in result["detections"]:
                    x1, y1, x2, y2 = det["box"]
                    draw.rectangle((x1, y1, x2, y2), outline="#0ca58c", width=3)
                    draw.text(
                        (x1 + 4, max(0, y1 + 4)),
                        f"{det['label']} {det['confidence']:.0%}",
                        fill="#ffffff",
                        stroke_width=2,
                        stroke_fill="#111827",
                    )
                args.annotated.parent.mkdir(parents=True, exist_ok=True)
                im.save(args.annotated)
            emit(result, args.json)
    elif args.command == "benchmark":
        if not 1 <= args.runs <= 100 or not 0 <= args.warmup <= 20:
            p.error("runs must be 1–100 and warmup 0–20")
        emit(benchmark(args.images, args.models, args.runs, args.warmup, args.threads), args.output)
    elif args.command == "evaluate":
        from .evaluation import evaluate_coco

        if args.limit < 0:
            p.error("limit cannot be negative")
        emit(
            evaluate_coco(Engine(), args.model, args.annotations, args.images, args.limit, args.confidence),
            args.output,
        )


if __name__ == "__main__":
    main()
