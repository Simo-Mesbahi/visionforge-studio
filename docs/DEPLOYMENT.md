# Deployment guide

## Public browser studio — GitHub Pages

The repository's GitHub Pages source is GitHub Actions. The workflow validates
the code against the pinned pretrained artifacts, builds a static `dist/` folder,
runs real browser tests and deploys the exact tested site artifact on a successful
main-branch run. The deployment uses the repository project-page path and no
backend, GPU cloud account, API key or third-party inference service. The build is
self-hosted, including ONNX WASM, weights and their licensing notices.

For another static host (Cloudflare Pages, Render Static, Nginx, etc.) serve the
contents of `dist/` built via `npm ci && npm run build`; make sure WebAssembly
binary files have application/wasm MIME type and the HTTPS origin serves model files.
The Pages build is below 100 MB; do not commit model weights or node_modules.

## Local API (CPU)

Use Python 3.12 and a clean virtual environment in the repository.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
visionforge models fetch --all
uvicorn visionforge.api:app --host 127.0.0.1 --port 8000
```

Local OpenAPI/Swagger: http://127.0.0.1:8000/docs. When a key is configured, use the Swagger **Authorize** action for the documented X-API-Key security scheme.

```bash
curl -F "image=@web/samples/coffee.jpg" -F "model=yolox-s" \
  http://127.0.0.1:8000/v1/detect
curl -F "images=@web/samples/coffee.jpg" -F "images=@web/samples/chelsea.jpg" \
  -F "model=nanodet-plus" http://127.0.0.1:8000/v1/detect/batch
```

On Windows use `curl.exe` rather than a PowerShell alias.

## Container / Compose

`docker compose up --build -d` publishes only to local loopback. It downloads
pinned models at build time. Use a clean rebuild with the verified manifest for
any model update. Docker is not needed for the browser studio. The API image
runs one non-root process with CPU/memory caps and read-only root.

```bash
docker compose up --build -d
curl http://127.0.0.1:8000/health/ready
docker compose logs -f visionforge
```

For remote use configure a strong key, enforce TLS and rate limits at a
reverse proxy (and don't expose the container port directly). In addition to
`X-API-Key` for API requests and metrics, consider organizational OIDC/mTLS at
the gateway. Mount secrets using the platform; never add them to git or public UI.

## GPU option (operator-managed)

ONNX Runtime GPU is optional and needs a compatible NVIDIA driver, CUDA 12.x
and cuDNN 9 for ORT 1.22.1; consult the official compatibility table:
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html

Use a separate venv, remove the CPU ORT distribution, and install matching
GPU distribution (do not keep both in one environment):

```bash
python -m pip uninstall onnxruntime
python -m pip install onnxruntime-gpu==1.22.1
export VF_PROVIDER=CUDAExecutionProvider
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
uvicorn visionforge.api:app --host 127.0.0.1 --port 8000
```

For operators, the engine fails readiness if the requested provider is not
initialized. Some operators may still be scheduled on CPU by ORT. No CUDA
hardware was validated in the reference run; benchmark with the target GPU.

## Production templates

- `render.yaml` is an **optional** free evaluation-service blueprint, not an
  active service. It enables the small NanoDet model, requests API-key
  generation and turns off public Swagger. Free hosting is not a production SLA.
- `deploy/kubernetes.yaml` is an operator reference: create secret separately,
  replace local image with a registry digest, choose resources empirically,
  install metrics-server if using HPA, and terminate TLS at a trusted ingress.
  Do not expose it directly; configure network policies and gateway access.
- Only the public static studio is automatically provisioned; no paid compute
  or private service deployment is created by this repository.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| VF_WEIGHTS_DIR | ./models/weights | Operator-controlled artifact directory |
| VF_MODEL_IDS | all three IDs | Comma-separated enabled models |
| VF_DEFAULT_MODEL | yolox-s | Preloaded model |
| VF_PROVIDER | CPUExecutionProvider | Optional CUDAExecutionProvider |
| VF_ORT_THREADS | 2 | Per-session intra-op threads (1–16) |
| VF_CACHE_SESSIONS | 1 | Maximum cached sessions (1–3) |
| VF_MAX_CONCURRENT | 2 | In-flight upload/inference slots per process |
| VF_API_KEY | unset | Required header if set |
| VF_REQUIRE_API_KEY | false | Fail startup if key needed and absent |
| VF_DOCS | true | Disable Swagger/OpenAPI on private deployment |

## Operational checks

Test readiness, CPU/RSS and concurrency under representative image sizes,
codec inputs, model mix and gateway limits. The container definitions and K8s
manifest are deployment-ready references, not a claim of tested cluster
capacity. The public CI verifies Python/browser workflows.

## Reproduce the local load smoke test

Start the API with `VF_MODEL_IDS=nanodet-plus`, `VF_DEFAULT_MODEL=nanodet-plus`,
`VF_MAX_CONCURRENT=2`, `VF_ORT_THREADS=2` and one Uvicorn worker. In a second
terminal (set the same API key if configured):

```bash
python scripts/load_test.py --requests 40 --concurrency 1 2 8 --output reports/load-test.json
```

This tool is intentionally loopback-only. It verifies explicit 429 backpressure
rather than retrying or suppressing errors. See the recorded measurements in
[LOAD_TEST.md](../reports/LOAD_TEST.md).
