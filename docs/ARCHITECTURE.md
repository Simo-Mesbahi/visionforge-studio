# Architecture

```mermaid
flowchart LR
  A[Local user media] --> B[Bounded decoder / EXIF]
  B --> C[Model-aware letterbox]
  C --> D[Browser Worker / ONNX WASM]
  D --> E[Decode / class-aware NMS]
  E --> F[Canvas, tables, JSON / CSV / PNG]
  R[Artifact registry: hash + source + schema] --> D
  U[Authorized API client] --> G[Auth / byte & concurrency guard]
  G --> H[FastAPI / ONNX CPU or CUDA]
  R --> H
  H --> I[Versioned JSON + Prometheus]
```

## Design decisions

1. **One manifest, two runtimes.** The canonical schema lives at
   `src/visionforge/data/catalog.json`. Both engines share class ordering, original
   coordinate conventions and shape/signature checks. Python and JS have deterministic
   fixture tests for adapters; actual pretrained inference tests also run independently.
2. **Trust boundary.** Artifact origin and SHA-256 pinned; weights never taken from
   user-uploaded model files. No runtime external network dependency in browser once
   same-origin assets have loaded. Media and outputs stay client-side.
3. **Performance.** ONNX Runtime, bounded pre-NMS candidate ranking, optimized NumPy
   decoding, in-process LRU sessions and one browser Worker. WASM uses one thread
   for compatibility without cross-origin isolation. INT8 is a storage profile, not a
   guaranteed acceleration. Benchmark with the target runtime/hardware.
4. **Backpressure.** One pending browser inference; video displays only the exact sampled
   frame with its boxes, target maximum four samples/sec (device speed may be lower).
   The server rejects excess concurrent requests (429) before upload parsing. K8s
   reference keeps state per replica. No queue or database is required for interactive requests.
5. **Resilience.** Distinguish live/ready endpoints. Bad inputs receive explicit errors.
   Batch records preserve index and per-item status. Cancellation terminates the Worker.
   No fake detections or silent fallback to a different model.
6. **Scalability boundaries.** Public Pages distribution is static and computation scales
   with visitors' own devices. Python service remains independently deployable behind
   a trusted gateway. Production bulk/video workloads should implement durable queued
   jobs, storage access controls and load validation appropriate to the deployment.

## Inference contracts

All box coordinates are `[x_min,y_min,x_max,y_max]` in the oriented source image's
pixel space, clipped to dimensions. Browser video frames are downsampled to a max
dimension of 1280 before inference; their reported coordinates use that captured
frame. Sizes for still photos remain the original oriented dimensions. Confidence
is a model score, not a calibrated probability of correctness.

YOLOX-S: RGB 640, top-left padding 114, output raw grid offsets, objectness ×
class probability. NanoDet-Plus: centered 416, per-channel normalization and
three feature-level distributions reg_max=7. Softmax expectation determines box
distances. Class-aware greedy NMS uses continuous-coordinate IoU. The adapters
follow the pinned OpenCV Zoo model-specific examples, with independent implementations.
Pillow and browser Canvas may differ slightly in interpolation, so bitwise image
and detection parity across platforms is not asserted.

## Observability

`/health/live` checks process availability. `/health/ready` is successful only after
the default verified model session loads. GPU provider requested but unavailable
is a startup failure. A non-default model can be missing; the registry reports its
artifact state and inference returns a model-unavailable error. The metric endpoint
exposes aggregate requests/status, inference count by registered model and cumulative
inference duration; no user identifiers, paths or media in labels.
