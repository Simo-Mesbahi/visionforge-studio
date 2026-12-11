# Initial CPU benchmark

Executed on x86_64 using Python 3.12.16 and ONNX Runtime 1.22.1, 2 ORT threads.
Three actual photographs; two warm-up runs and five measured runs per image/model (15 measured runs/model).
No network, file decoding or model load included in pipeline measurements.

| Model | Artifact (MB) | p50 pipeline (ms) | p95 pipeline (ms) | p50 inference (ms) |
|---|---:|---:|---:|---:|
| nanodet-plus | 3.80 | 23.70 | 26.50 | 16.88 |
| yolox-s | 35.86 | 169.06 | 228.37 | 157.37 |
| yolox-s-int8 | 9.08 | 549.49 | 749.55 | 537.85 |

Observations: NanoDet is the fastest profile on this CPU. YOLOX-S INT8 reduces artifact size by about 75%, but under this runtime it ran slower than FP32. This does not establish which model is more accurate. Full COCO validation remains separate.

Raw artifacts and all outputs: [benchmark.json](benchmark.json).
