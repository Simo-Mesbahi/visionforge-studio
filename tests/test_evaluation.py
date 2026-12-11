"""Validate the official COCO evaluator integration with controlled synthetic annotations."""

import json

import pytest
from PIL import Image

from visionforge.evaluation import evaluate_coco

pytest.importorskip("pycocotools")


@pytest.mark.parametrize("detect,expected", [(True, 1.0), (False, 0.0)])
def test_coco_metric_sanity(tmp_path, detect, expected):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "image.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "file_name": "image.png", "width": 100, "height": 100}],
                "categories": [{"id": 17, "name": "cat", "supercategory": "animal"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 17,
                        "bbox": [20, 20, 40, 40],
                        "area": 1600,
                        "iscrowd": 0,
                    }
                ],
            }
        )
    )

    class FakeEngine:
        def detect_bytes(self, data, **kwargs):
            return {
                "width": 100,
                "height": 100,
                "detections": [
                    {"class_id": 15, "label": "cat", "confidence": 0.95, "box": [20, 20, 60, 60]}
                ]
                if detect
                else [],
            }

    r = evaluate_coco(FakeEngine(), "yolox-s", annotations, tmp_path)
    assert r["image_count"] == 1
    assert r["metrics"]["map_50_95"] == pytest.approx(expected)
