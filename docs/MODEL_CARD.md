# Model cards and validation boundaries

**Task:** multi-class object detection, pretrained COCO vocabulary (80 categories).
No biometric identification, OCR, medical diagnosis or defect-specific labels.
Every artifact is pinned to an upstream OpenCV Zoo revision and SHA-256.
The source license for both model families is Apache 2.0; read each model card and
the bundled license before downstream redistribution/deployment.

| Profile | Architecture | Input | Size (decimal) | Upstream COCO mAP (50:95) | Upstream AP50 |
|---|---|---:|---:|---:|---:|
| NanoDet-Plus | m-plus-1.5x | 416 | 3.8 MB | 30.4% | 45.9% |
| YOLOX-S | anchor-free detector | 640 | 35.9 MB | 40.5% | 59.3% |
| YOLOX-S INT8 | quantized YOLOX-S | 640 | 9.1 MB | Not stated | Not stated |

Sources: [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox),
[OpenCV Zoo NanoDet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_nanodet).
Numbers are upstream COCO val reports, not an independent rerun.

## Reproduce latency

```bash
visionforge models fetch --all
visionforge benchmark web/samples/chelsea.jpg web/samples/coffee.jpg web/samples/astronaut.jpg \
  --runs 5 --warmup 2 --threads 2 --output reports/benchmark.json
```

The committed JSON contains actual per-image/per-run durations and output boxes,
a hardware/software environment description and artifact checksums. The browser
laboratory compares the same image, warms each artifact and measures three runs
locally. Palette, score thresholds and UI do not affect underlying model weights.
Compare p50/p95 on the same hardware; the INT8 model can be slower due to operator
support and conversion overhead. Never interpret confidence as dataset accuracy.

## Reproduce COCO detection quality independently

Download official COCO 2017 validation images and annotations from
https://cocodataset.org/#download under their dataset terms. Then:

```bash
python -m pip install -e ".[eval]"
visionforge evaluate --model yolox-s --annotations /data/annotations/instances_val2017.json \
  --images /data/val2017 --output outputs/coco-yolox-s.json
# Optional smoke subset: add --limit 50 (not comparable to full COCO).
```

The evaluator uses pycocotools COCOeval, sparse official category IDs, xywh boxes,
a disclosed confidence floor (default 0.01) and COCO max-detection conventions.
NMS uses the registered default IoU and a bounded candidate list. Compare on the
same split and preprocessing. A full COCO validation was not performed for this
initial release.

## Custom data / training path

Use a lawful, representative labeled dataset with a train/validation/untouched
test partition. Train a new YOLOX model in an isolated training environment using
the official project, train/val COCO annotations and a pinned upstream revision:
https://github.com/Megvii-BaseDetection/YOLOX. Export to ONNX and review actual tensor
names/shapes, decoder, color order and class list. Register a new immutable model ID
only after its measured validation and license review; don't accept arbitrary models
from public uploads. The current registry is intentionally fixed to three tested
COCO variants. Industrial defect recognition, segmentation and tracking need their
own validated adapters/datasets and are not claimed by this release.
