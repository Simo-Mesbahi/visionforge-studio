"""Versioned, bounded, stateless FastAPI inference service."""

from __future__ import annotations

import hmac
import logging
import os
import threading
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader

from . import __version__
from .catalog import CLASSES, ModelError
from .engine import Engine
from .processing import MAX_IMAGE_BYTES, ImageError
from .schemas import BatchResponse, DetectionResult

log = logging.getLogger("visionforge")
MAX_BATCH = 8
MAX_BATCH_BYTES = 48 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: Counter = Counter()
        self.inferences: Counter = Counter()
        self.seconds: Counter = Counter()

    def request(self, route: str, status: int) -> None:
        with self.lock:
            self.requests[route, status] += 1

    def result(self, result: dict) -> None:
        with self.lock:
            model = result["model"]
            self.inferences[model] += 1
            self.seconds[model] += result["timings_ms"]["total"] / 1000

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE visionforge_requests_total counter"]
            lines += [
                f'visionforge_requests_total{{route="{r}",status="{s}"}} {v}'
                for (r, s), v in sorted(self.requests.items())
            ]
            lines += ["# TYPE visionforge_inferences_total counter"]
            lines += [
                f'visionforge_inferences_total{{model="{m}"}} {v}'
                for m, v in sorted(self.inferences.items())
            ]
            lines += ["# TYPE visionforge_inference_duration_seconds_sum counter"]
            lines += [
                f'visionforge_inference_duration_seconds_sum{{model="{m}"}} {v:.6f}'
                for m, v in sorted(self.seconds.items())
            ]
        return "\n".join(lines) + "\n"


class RequestGuard:
    """Authenticate and reserve limited capacity before parsing multipart uploads."""

    def __init__(self, app, *, key: str, concurrency: int, metrics: Metrics):
        self.app = app
        self.key = key.encode("utf-8")
        self.gate = threading.BoundedSemaphore(concurrency)
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        headers = dict(scope.get("headers", []))
        request_id = uuid.uuid4().hex
        guarded = path in ("/v1/detect", "/v1/detect/batch") and scope["method"] == "POST"
        status = 500

        async def secured_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = list(message.get("headers", [])) + [
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store"),
                ]
            await send(message)

        async def reject(code, detail, extra=None):
            await JSONResponse(
                {"detail": detail, "request_id": request_id}, status_code=code, headers=extra or {}
            )(scope, receive, secured_send)
            if guarded:
                self.metrics.request(path, code)

        if self.key and (path.startswith("/v1/") or path == "/metrics"):
            supplied = headers.get(b"x-api-key", b"")
            if not hmac.compare_digest(supplied, self.key):
                return await reject(401, "Invalid or missing API key")
        if not guarded:
            return await self.app(scope, receive, secured_send)
        limit = (MAX_BATCH_BYTES if path.endswith("/batch") else MAX_IMAGE_BYTES) + 1024 * 1024
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return await reject(400, "Invalid Content-Length")
        if length > limit:
            return await reject(413, "Request exceeds upload budget")
        if not self.gate.acquire(blocking=False):
            return await reject(429, "Inference capacity busy; retry later", {"Retry-After": "2"})
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise HTTPException(status_code=413, detail="Request exceeds upload budget")
            return message

        try:
            await self.app(scope, limited_receive, secured_send)
        finally:
            self.gate.release()
            self.metrics.request(path, status)


async def read_image(upload: UploadFile) -> bytes:
    if upload.content_type and upload.content_type not in ALLOWED_MIME:
        raise HTTPException(415, "Only JPEG, PNG or WebP images are accepted")
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 12 MiB")
    return data


def create_app(
    engine_factory=Engine, *, api_key: str | None = None, concurrency: int | None = None
) -> FastAPI:
    key = os.getenv("VF_API_KEY", "") if api_key is None else api_key
    if os.getenv("VF_REQUIRE_API_KEY", "false").lower() == "true" and not key:
        raise RuntimeError("API key is required for this deployment")
    slots = int(os.getenv("VF_MAX_CONCURRENT", "2")) if concurrency is None else concurrency
    if not 1 <= slots <= 16:
        raise ValueError("Invalid concurrency limit")
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = None
        try:
            engine = engine_factory()
            await run_in_threadpool(engine.get_session, engine.default)
            app.state.engine = engine
        except Exception:
            # No input filenames or media bytes are logged.
            log.exception("Model service not ready; provision verified weights and restart")
        yield
        app.state.engine = None

    docs = os.getenv("VF_DOCS", "true").lower() == "true"
    app = FastAPI(
        title="VisionForge Inference API",
        version=__version__,
        description="Private, stateless ONNX inference. Boxes are original-image xyxy pixels.",
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
        lifespan=lifespan,
    )
    app.add_middleware(RequestGuard, key=key, concurrency=slots, metrics=metrics)
    secured = (
        [Security(APIKeyHeader(name="X-API-Key", scheme_name="VisionForgeKey", auto_error=False))]
        if key
        else []
    )

    def get_engine(request: Request):
        if getattr(request.app.state, "engine", None) is None:
            raise HTTPException(503, "Model service not ready")
        return request.app.state.engine

    def detect(engine, data, model, confidence, iou, max_detections):
        if model is not None and model not in engine.enabled:
            raise HTTPException(422, "Unknown or disabled model")
        try:
            return engine.detect_bytes(
                data, model_id=model, confidence=confidence, iou=iou, max_detections=max_detections
            )
        except ImageError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ModelError as exc:
            log.warning("Verified model unavailable")
            raise HTTPException(503, "Requested model unavailable") from exc

    @app.get("/")
    def root():
        return {
            "service": "VisionForge Studio",
            "version": __version__,
            "documentation": "/docs" if docs else None,
            "health": "/health/ready",
        }

    @app.get("/health/live")
    def liveness():
        return {"status": "ok"}

    @app.get("/health/ready")
    def readiness(request: Request):
        engine = get_engine(request)
        return {"status": "ready", "default_model": engine.default, "provider": engine.provider}

    @app.get("/v1/models", dependencies=secured)
    def models(request: Request):
        return {"schema_version": 1, "models": get_engine(request).list_models(), "classes": CLASSES}

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=secured)
    def prometheus():
        return metrics.render()

    @app.post("/v1/detect", response_model=DetectionResult, dependencies=secured)
    async def detect_one(
        request: Request,
        image: Annotated[UploadFile, File()],
        model: Annotated[str | None, Form()] = None,
        confidence: Annotated[float | None, Form(ge=0.01, le=0.99)] = None,
        iou: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
        max_detections: Annotated[int, Form(ge=1, le=300)] = 100,
    ):
        engine = get_engine(request)
        try:
            data = await read_image(image)
            result = await run_in_threadpool(detect, engine, data, model, confidence, iou, max_detections)
            metrics.result(result)
            return result
        finally:
            await image.close()

    @app.post("/v1/detect/batch", response_model=BatchResponse, dependencies=secured)
    async def detect_batch(
        request: Request,
        images: Annotated[list[UploadFile], File()],
        model: Annotated[str | None, Form()] = None,
        confidence: Annotated[float | None, Form(ge=0.01, le=0.99)] = None,
        iou: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
        max_detections: Annotated[int, Form(ge=1, le=300)] = 100,
    ):
        engine = get_engine(request)
        try:
            if not 1 <= len(images) <= MAX_BATCH:
                raise HTTPException(422, f"Batch must contain 1–{MAX_BATCH} images")
            if model is not None and model not in engine.enabled:
                raise HTTPException(422, "Unknown or disabled model")
            results = []
            total_bytes = 0
            for index, image in enumerate(images):
                try:
                    data = await read_image(image)
                    total_bytes += len(data)
                    if total_bytes > MAX_BATCH_BYTES:
                        raise HTTPException(413, "Batch exceeds cumulative size limit")
                    result = await run_in_threadpool(
                        detect, engine, data, model, confidence, iou, max_detections
                    )
                    metrics.result(result)
                    results.append({"index": index, "status": "ok", "result": result})
                except HTTPException as exc:
                    results.append(
                        {"index": index, "status": "error", "code": exc.status_code, "message": exc.detail}
                    )
            return {
                "schema_version": 1,
                "items": results,
                "succeeded": sum(item["status"] == "ok" for item in results),
            }
        finally:
            for image in images:
                await image.close()

    return app


app = create_app()
