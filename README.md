<div align="center">
<img src="web/logo.svg" alt="VisionForge" width="84"/>

# VisionForge Studio

**Private by design. Real computer vision. Reproducible MLOps.**

Multi-model object detection · On-device WebAssembly · Versioned FastAPI · CPU & optional CUDA

[![Quality gates](https://github.com/Simo-Mesbahi/visionforge-studio/actions/workflows/quality-and-pages.yml/badge.svg)](https://github.com/Simo-Mesbahi/visionforge-studio/actions/workflows/quality-and-pages.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-Python%20%2F%20Web-087F72)
![Models](https://img.shields.io/badge/Models-Apache%202.0-2088FF)
![Release](https://img.shields.io/badge/Release-v0.1.0-102A36)

**[Launch the live studio](https://simo-mesbahi.github.io/visionforge-studio/)** · [Architecture](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md) · [Model cards](docs/MODEL_CARD.md)

</div>

## Studio in action

![Actual YOLOX-S browser inference on the CC0 coffee sample](docs/assets/studio.jpg)

*Screenshot of real local WebAssembly inference, not a mockup.*

## What makes this project different?

VisionForge is an end-to-end computer vision system with a privacy-first public
studio and independently deployable backend. Instead of a toy notebook
or a mock dashboard, it executes actual pretrained ONNX graphs, handles image
validation, restores model coordinates, offers data exports, and measures
latency with reproducible inputs. The *same* versioned model registry drives
both runtimes without requiring a cloud GPU or paid inference token.

### Capabilities

| Studio | ML engineering | API & deployment |
|---|---|---|
| Single and batch photo analysis | YOLOX-S FP32 + INT8 and NanoDet-Plus | FastAPI / OpenAPI |
| Local video and camera frame sampling | 80 COCO classes, class-aware NMS | Single/batch inference |
| Annotated canvas and class filters | Model-specific letterbox and decoders | Health and Prometheus |
| Confidence/IoU controls | Pinned checksums, model provenance | API-key guard + limits |
| JSON, CSV, PNG exports | CPU latency report + browser lab | Docker/Compose, optional CUDA |
| Responsive public UI | COCOeval evaluation CLI | CI/CD, optional K8s and Render blueprint |

Three real sample photos and no sign-in needed for the studio. Images and
camera frames stay in the browser. Only static assets are fetched. For the
server API a caller deliberately sends media to the chosen server.

### Model profiles (upstream reports, not independent accuracy results)

| Model | Precision | Size | Input | Source COCO mAP |
|---|---|---:|---:|---:|
| NanoDet-Plus | FP32 | 3.8 MB | 416 | 30.4% |
| YOLOX-S (default) | FP32 | 35.9 MB | 640 | 40.5% |
| YOLOX-S INT8 | INT8 | 9.1 MB | 640 | Not reported |

Weights: explicitly Apache-2.0 licensed OpenCV Zoo model directories; see
[registry provenance](models/README.md) and [model card](docs/MODEL_CARD.md).
No invented accuracy or speed claims. Quantized artifact size is smaller;
runtime speed depends on the backend and machine.

## Architecture

```mermaid
flowchart LR
    A[Browser media] --> B[Local decoder]
    B --> C[ONNX Web Worker]
    C --> D[Boxes / exports / benchmark]
    M[Verified model registry] --> C
    M --> F[Python ONNX engine]
    E[Authorized API client] --> G[FastAPI guard]
    G --> F
    F --> H[Versioned results / telemetry]
```

## Measured performance

See [the measured CPU benchmark](reports/BENCHMARK.md),
[raw per-run JSON](reports/benchmark.json), and [local API load test](reports/LOAD_TEST.md).
The first test of the deployed workflow validated the real browser pipeline and Docker container. Execute the model laboratory on
your own hardware to compare warm p50/p95 in WebAssembly. These three sample
images are not a model-accuracy benchmark. The included evaluator performs
official COCO metric calculations against externally supplied labeled data.

## Quick start (no paid APIs)

### Browser locally

```bash
git clone https://github.com/Simo-Mesbahi/visionforge-studio.git
cd visionforge-studio
npm ci --ignore-scripts
npm run build
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8080. The build downloads and verifies the artifacts.
Do not open index.html via file:// (the Worker requires HTTP(S)).
Python 3.12+ and Node 22+ recommended.

### Python/API

```bash
python -m venv .venv
# Activate .venv for your OS.
pip install -r requirements.lock.txt
pip install -e . --no-deps
visionforge models fetch --all
visionforge detect web/samples/coffee.jpg --model yolox-s --annotated outputs/coffee.png
uvicorn visionforge.api:app --host 127.0.0.1 --port 8000
```

Open Swagger at http://127.0.0.1:8000/docs.

```bash
curl -F "image=@web/samples/coffee.jpg" -F "model=yolox-s" \
  http://127.0.0.1:8000/v1/detect
```

| Method | Route | Purpose |
|---|---|---|
| GET | `/health/live` | Process health |
| GET | `/health/ready` | Verified default model ready |
| GET | `/v1/models` | Registry and availability |
| POST | `/v1/detect` | Image detection |
| POST | `/v1/detect/batch` | Up to 8 images, per-item outcomes |
| GET | `/metrics` | Aggregated Prometheus counters |

### Docker

```bash
docker compose up --build -d
curl http://127.0.0.1:8000/health/ready
```

See [deployment details](docs/DEPLOYMENT.md) for environment variables,
remote API protection, GPU prerequisites, optional Render and Kubernetes.

## Repository layout

```text
src/visionforge/     typed service contracts, model registry, engine & CLI
web/                browser studio, independent Worker and JS adapters
models/             model provenance & licenses (downloaded weights ignored)
scripts/            reproducible static build & real browser smoke tests
tests/              Python and JS geometry, security and real-model tests
reports/            measured benchmark artifact
deploy/             container-orchestration reference
docs/               architecture, model cards, deployment and roadmap
.github/workflows/  automated quality gates & Pages publication
```

## Verification

[Dependency advisory scan](reports/DEPENDENCY_AUDIT.md) · [Validation boundaries](docs/ROADMAP.md).

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
visionforge models fetch --all
VF_TEST_REAL=1 python -m pytest -q
ruff check src tests scripts
npm test
npm run build
python -m playwright install chromium --only-shell
python scripts/smoke_browser.py
```

Windows PowerShell: set `$env:VF_TEST_REAL="1"` before pytest. The
CI pipeline runs both adapter test suites, checks actual ONNX results, and
validates exports, batches, responsive layout and browser network isolation
before deploying. Use `VF_BROWSER_EXECUTABLE` to point to an installed Chromium.

## Deployment status and scope

The public demo is a static GitHub Pages project deployed from the validated
build. No paid resources are required. The Python service is an independently
runnable deployment target; remote CPU/GPU service, Docker runtime and production
load/cluster validation depend on operator infrastructure.

See [Security](SECURITY.md), [sample credits](web/samples/NOTICE.md),
[validation boundaries](docs/MODEL_CARD.md) and [roadmap](docs/ROADMAP.md).

**Author:** Simo El Mesbahi · Data Science / AI / ML Engineering

This release is a computer vision engineering demonstration, not a
safety-critical or domain-validated inspection system.

## Licensing

Third-party model artifacts are Apache-2.0, and ONNX Runtime Web is distributed
with its MIT license and applicable third-party notices. Sample photographs
have CC0/public-domain provenance. See the accompanying notices. No inference
service or third-party dataset rights are implied.
