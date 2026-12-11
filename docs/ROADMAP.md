# Engineering roadmap

## Implemented in v0.1

- Three real pretrained model artifacts, two model architectures, image and batch
  inference, browser video/camera sampled frames, detailed detections and exports.
- Reproducible CPU latency report; browser benchmark; COCO evaluation CLI.
- Browser on-device deployment and Linux CPU container/API; optional CUDA path.
- CI tests, data/asset licenses, documentation, minimal CI permissions and
  reproducible artifact checksums.

## Validation before production

1. Full COCO validation and independently annotated domain data; model promotion
   gated on precision, recall, mAP, latency and regression thresholds.
2. Target GPU benchmarking and quantized model kernel profiling.
3. Cross-browser physical-device matrix (iOS Safari, Firefox and Chrome), CPU/RSS,
   sustained load and reverse-proxy security tests.
4. For industrial CV: labeled defects, dataset versioning, calibrated threshold
   selection, PR curves and drift monitoring with governed feedback.
5. If needed, purpose-specific segmentation and multi-object tracking adapters
   with separate tests; queue/background jobs and object storage for long videos.
6. Production auth, quotas, disaster recovery and observability SLOs at the
   deployment layer. Avoid paid GPU services until workload and budget justify them.
