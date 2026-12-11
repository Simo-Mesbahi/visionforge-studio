"""Real COCO evaluation; pycocotools is optional and deliberately not in serving runtime."""

from __future__ import annotations

from pathlib import Path

from .catalog import CLASSES, COCO_IDS
from .engine import Engine


def evaluate_coco(
    engine: Engine,
    model_id: str,
    annotations: Path,
    image_root: Path,
    limit: int = 0,
    confidence: float = 0.01,
) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(annotations))
    image_ids = sorted(gt.getImgIds())
    if limit:
        image_ids = image_ids[:limit]
    if not image_ids:
        raise ValueError("No images to evaluate")
    category_ids = sorted(set(gt.getCatIds()).intersection(COCO_IDS))
    if not category_ids:
        raise ValueError("No COCO category IDs found")
    for cid in category_ids:
        if gt.cats[cid]["name"] != CLASSES[COCO_IDS.index(cid)]:
            raise ValueError(f"COCO category name does not match registry for category ID {cid}")
    image_root = image_root.resolve()
    predictions = []
    for image_id in image_ids:
        record = gt.imgs[image_id]
        path = (image_root / record["file_name"]).resolve()
        if not path.is_relative_to(image_root):
            raise ValueError("Annotation file references a path outside the image root")
        if path.stat().st_size > 12 * 1024 * 1024:
            raise ValueError("Evaluation image exceeds size budget")
        result = engine.detect_bytes(path.read_bytes(), model_id=model_id, confidence=confidence)
        if (record["width"], record["height"]) != (result["width"], result["height"]):
            raise ValueError(f"Annotation dimensions do not match decoded image: {image_id}")
        for det in result["detections"]:
            x1, y1, x2, y2 = det["box"]
            cat_id = COCO_IDS[det["class_id"]]
            if cat_id in category_ids:
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": cat_id,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": det["confidence"],
                    }
                )
    if predictions:
        gt.dataset.setdefault("info", {})
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {
            "images": [gt.imgs[i] for i in image_ids],
            "categories": list(gt.cats.values()),
            "annotations": [],
        }
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = category_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    keys = [
        "map_50_95",
        "ap50",
        "ap75",
        "ap_small",
        "ap_medium",
        "ap_large",
        "ar1",
        "ar10",
        "ar100",
        "ar_small",
        "ar_medium",
        "ar_large",
    ]
    metrics = {
        k: round(float(v), 6) if v >= 0 else None for k, v in zip(keys, evaluator.stats, strict=True)
    }
    return {
        "model": model_id,
        "image_count": len(image_ids),
        "category_count": len(category_ids),
        "confidence_floor": confidence,
        "prediction_count": len(predictions),
        "annotation_file": annotations.name,
        "is_subset": len(image_ids) < len(gt.getImgIds()),
        "metrics": metrics,
    }
