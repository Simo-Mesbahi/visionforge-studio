# Model registry and provenance

The catalog is the source of truth for artifact identity, preprocessing and decoding.
All three ONNX artifacts originate from the **OpenCV Zoo** commit recorded in
`src/visionforge/data/catalog.json`. Both model directories explicitly carry Apache 2.0 licenses;
the full license is included alongside the manifest. See each model's source URL.

- NanoDet-Plus (m-plus-1.5x 416): FP32, three FPN outputs, distribution-focal-loss decoding.
- YOLOX-S: FP32, 640px, grid/stride decode.
- YOLOX-S INT8: quantized YOLOX-S artifact. Its accuracy is **not** assumed equal to FP32.
- Classes: 80 COCO categories; class indices map to sparse official COCO category IDs.

Published COCO numbers in the catalog are upstream FP32 metrics (percent), not
VisionForge measurements. The INT8 model intentionally has null accuracy until
evaluated on annotated data. The app does not claim domain-specific accuracy.

Weights are not committed. Download from the **exact pinned source** and verify
the published Git LFS SHA-256 and byte length before atomic installation. No
pickle checkpoints, arbitrary URLs or runtime model uploads are accepted.
