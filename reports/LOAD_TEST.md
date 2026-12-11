# API load smoke test — 2026-12-11

**Model:** NanoDet-Plus (3.8 MB, pretrained verified ONNX).
**Target:** local Uvicorn/FastAPI, one CPU process, two ONNX intra-operation
threads, two admitted requests; authenticated loopback HTTP.
**Method:** 40 requests per scenario, same real CC0 coffee JPEG, one warm-up
per scenario, no automatic retry. End-to-end request latencies include HTTP and
image decoding. These are limited local measurements, not production SLOs.

| Concurrent clients | Requests | HTTP 200 | HTTP 429 | Other status | Successes/s | p50 (200) | p95 (200) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 40 | 0 | 0 | 27.37 | 38.35 ms | 41.63 ms |
| 2 | 40 | 40 | 0 | 0 | 48.93 | 39.80 ms | 44.89 ms |
| 8 | 40 | 4 | 36 | 0 | 40.85 | 51.37 ms | 57.67 ms |

No unexpected response codes in 120 measured requests. Under an eight-client
burst the admission guard returned 429 for excess concurrent work instead of
queuing unbounded uploads. The burst success rate is not a capacity target;
apply appropriate retry policy/gateway queues, horizontal scaling and a sustained
representative stress test before production. [Raw data](load-test.json).
