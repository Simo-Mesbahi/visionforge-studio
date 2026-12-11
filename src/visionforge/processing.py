"""Model-specific preprocessing and deterministic, bounded detection postprocessing."""

from __future__ import annotations

import io
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .catalog import CLASSES

MAX_PIXELS = 24_000_000
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_CANDIDATES = 1500
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageError(ValueError):
    """Rejected media, dimensions or size."""


@dataclass(frozen=True)
class Transform:
    width: int
    height: int
    resized_w: int
    resized_h: int
    left: int
    top: int

    def original(self, boxes: np.ndarray) -> np.ndarray:
        boxes = boxes.copy().astype(np.float64)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - self.left) * self.width / self.resized_w
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - self.top) * self.height / self.resized_h
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self.width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self.height)
        return boxes


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ImageError("Image must be between 1 byte and 12 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in ALLOWED_FORMATS:
                    raise ImageError("Only JPEG, PNG and WebP are accepted")
                if source.width * source.height > MAX_PIXELS or max(source.size) > 16000:
                    raise ImageError("Image exceeds dimension or pixel budget")
                if getattr(source, "n_frames", 1) != 1:
                    raise ImageError("Animated images are not supported; upload a still frame")
                source.load()
                source = ImageOps.exif_transpose(source)
                if source.mode in ("RGBA", "LA") or "transparency" in source.info:
                    rgba = source.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    return Image.alpha_composite(background, rgba).convert("RGB")
                return source.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageError("Image exceeds pixel budget") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if isinstance(exc, ImageError):
            raise
        raise ImageError("Invalid or truncated image") from exc


def preprocess(image: Image.Image, spec: dict) -> tuple[np.ndarray, Transform]:
    size = spec["input_size"]
    width, height = image.size
    ratio = min(size / width, size / height)
    rw, rh = max(1, int(width * ratio)), max(1, int(height * ratio))
    config = spec["preprocess"]
    left = (size - rw) // 2 if config["placement"] == "center" else 0
    top = (size - rh) // 2 if config["placement"] == "center" else 0
    canvas = Image.new("RGB", (size, size), (config["padding"],) * 3)
    canvas.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
    array = np.asarray(canvas, dtype=np.float32)
    array = (array - np.array(config["mean"], np.float32)) / np.array(config["std"], np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None]), Transform(width, height, rw, rh, left, top)


@lru_cache(maxsize=8)
def grids(size: int, strides: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    coords, steps = [], []
    for stride in strides:
        y, x = np.mgrid[: size // stride, : size // stride]
        coords.append(np.column_stack((x.ravel(), y.ravel())))
        steps.append(np.full((x.size, 1), stride))
    return np.concatenate(coords).astype(np.float32), np.concatenate(steps).astype(np.float32)


def _yolox(outputs: dict[str, np.ndarray], spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = outputs[spec["output_name"]][0]
    grid, stride = grids(spec["input_size"], tuple(spec["strides"]))
    if pred.shape != (len(grid), 5 + len(CLASSES)):
        raise ValueError("Unexpected YOLOX output shape")
    center = (pred[:, :2] + grid) * stride
    wh = np.exp(np.clip(pred[:, 2:4], -16, 16)) * stride
    boxes = np.concatenate([center - wh / 2, center + wh / 2], axis=1)
    class_scores = pred[:, 4:5] * pred[:, 5:]
    cls = class_scores.argmax(axis=1)
    return boxes, class_scores[np.arange(len(cls)), cls], cls


def _nanodet(outputs: dict[str, np.ndarray], spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes, scores, ids = [], [], []
    for level in spec["outputs"]:
        stride = level["stride"]
        grid, _ = grids(spec["input_size"], (stride,))
        center = grid * stride + (stride - 1) / 2
        cls_scores = outputs[level["scores"]][0]
        raw = outputs[level["boxes"]][0]
        if cls_scores.shape != (len(grid), len(CLASSES)) or raw.shape != (len(grid), 32):
            raise ValueError("Unexpected NanoDet output shape")
        distributions = raw.reshape(-1, 4, 8).astype(np.float64)
        e = np.exp(distributions - distributions.max(axis=2, keepdims=True))
        distances = ((e / e.sum(axis=2, keepdims=True)) @ np.arange(8)) * stride
        boxes.append(np.concatenate((center - distances[:, :2], center + distances[:, 2:]), axis=1))
        cls = cls_scores.argmax(axis=1)
        scores.append(cls_scores[np.arange(len(cls)), cls])
        ids.append(cls)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(ids)


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    a = np.maximum(0, box[2:] - box[:2]).prod()
    b = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    inter = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(
        axis=1
    )
    union = a + b - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)


def nms(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, threshold: float, max_detections: int
) -> list[int]:
    order = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
    kept: list[int] = []
    while order.size and len(kept) < max_detections:
        i = int(order[0])
        kept.append(i)
        rest = order[1:]
        overlaps = iou_one(boxes[i], boxes[rest])
        order = rest[(classes[rest] != classes[i]) | (overlaps <= threshold)]
    return kept


def validate_options(confidence: float, iou: float, max_detections: int) -> None:
    if not (
        math.isfinite(confidence)
        and math.isfinite(iou)
        and 0.01 <= confidence <= 0.99
        and 0.05 <= iou <= 0.95
        and 1 <= max_detections <= 300
    ):
        raise ValueError("Detection parameters outside allowed range")


def postprocess(
    outputs: dict[str, np.ndarray],
    spec: dict,
    transform: Transform,
    confidence: float,
    iou: float,
    max_detections: int = 100,
) -> list[dict]:
    validate_options(confidence, iou, max_detections)
    decoder = _yolox if spec["architecture"] == "yolox" else _nanodet
    boxes, scores, ids = decoder(outputs, spec)
    boxes = transform.original(boxes)
    valid = (
        np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
        & (scores >= confidence)
        & (scores <= 1.000001)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
    boxes, scores, ids = boxes[valid], scores[valid], ids[valid]
    return [
        {
            "class_id": int(ids[j]),
            "label": CLASSES[int(ids[j])],
            "confidence": round(float(min(scores[j], 1.0)), 6),
            "box": [round(float(x), 3) for x in boxes[j]],
        }
        for j in nms(boxes, scores, ids, iou, max_detections)
    ]
