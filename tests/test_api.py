from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from visionforge.api import Metrics, RequestGuard, create_app
from visionforge.catalog import MODELS
from visionforge.processing import decode_image


class FakeEngine:
    enabled = tuple(MODELS)
    provider = "CPUExecutionProvider"
    default = "yolox-s"

    def get_session(self, model_id):
        return object()

    def list_models(self):
        return list(MODELS.values())

    def detect_bytes(self, data, **kwargs):
        with decode_image(data) as im:
            return {
                "schema_version": 1,
                "model": kwargs["model_id"] or self.default,
                "model_version": "2022nov",
                "model_sha256": MODELS[self.default]["sha256"],
                "width": im.width,
                "height": im.height,
                "provider": self.provider,
                "confidence_threshold": kwargs["confidence"] or 0.35,
                "iou_threshold": kwargs["iou"] or 0.45,
                "max_detections": kwargs["max_detections"],
                "detections": [],
                "timings_ms": {"preprocess": 1, "inference": 2, "postprocess": 1, "total": 4},
            }


def test_ready_liveness_and_auth(png):
    with TestClient(create_app(FakeEngine, api_key="unit-secret")) as c:
        assert c.get("/health/live").json() == {"status": "ok"}
        assert c.get("/health/ready").status_code == 200
        assert c.get("/v1/models").status_code == 401
        assert c.get("/metrics").status_code == 401
        r = c.post(
            "/v1/detect",
            headers={"x-api-key": "unit-secret"},
            files={"image": ("valid.png", png, "image/png")},
        )
        assert r.status_code == 200
        assert r.json()["width"] == 48
        assert len(r.headers["x-request-id"]) == 32
        assert r.headers["cache-control"] == "no-store"
        assert (
            "visionforge_inferences_total" in c.get("/metrics", headers={"x-api-key": "unit-secret"}).text
        )
        openapi = c.get("/openapi.json").json()
        assert "DetectionResult" in openapi["components"]["schemas"]
        assert openapi["components"]["securitySchemes"]["VisionForgeKey"]["name"] == "X-API-Key"
        assert openapi["paths"]["/v1/detect"]["post"]["security"] == [{"VisionForgeKey": []}]


def test_media_validation_and_options(png):
    with TestClient(create_app(FakeEngine, api_key="")) as c:
        assert c.post("/v1/detect", files={"image": ("bad.png", b"x", "image/png")}).status_code == 422
        assert c.post("/v1/detect", files={"image": ("bad.txt", png, "text/plain")}).status_code == 415
        assert (
            c.post(
                "/v1/detect", files={"image": ("valid.png", png, "image/png")}, data={"confidence": "2"}
            ).status_code
            == 422
        )
        assert (
            c.post(
                "/v1/detect", files={"image": ("valid.png", png, "image/png")}, data={"model": "wrong"}
            ).status_code
            == 422
        )
        assert (
            c.post(
                "/v1/detect",
                headers={"content-length": "999999999"},
                files={"image": ("valid.png", png, "image/png")},
            ).status_code
            == 413
        )


def test_batch_partial_error_and_file_limit(png):
    with TestClient(create_app(FakeEngine, api_key="")) as c:
        r = c.post(
            "/v1/detect/batch",
            files=[
                ("images", ("valid.png", png, "image/png")),
                ("images", ("bad.png", b"bad", "image/png")),
            ],
        )
        assert r.status_code == 200
        assert r.json()["succeeded"] == 1
        assert [x["status"] for x in r.json()["items"]] == ["ok", "error"]
        r = c.post("/v1/detect/batch", files=[("images", (f"{i}.png", png, "image/png")) for i in range(9)])
        assert r.status_code == 422


def test_failed_model_readiness():
    def missing():
        raise RuntimeError("Weights missing")

    with TestClient(create_app(missing, api_key="")) as c:
        assert c.get("/health/live").status_code == 200
        assert c.get("/health/ready").status_code == 503


def test_concurrency_gate_prevents_second_upload():
    async def scenario():
        active = asyncio.Event()
        release = asyncio.Event()

        async def blocked_app(scope, receive, send):
            active.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        guard = RequestGuard(blocked_app, key="", concurrency=1, metrics=Metrics())
        scope = {"type": "http", "method": "POST", "path": "/v1/detect", "headers": []}

        async def receive():
            return {"type": "http.request", "body": b""}

        sent_a = []
        sent_b = []

        async def send_a(msg):
            sent_a.append(msg)

        async def send_b(msg):
            sent_b.append(msg)

        first = asyncio.create_task(guard(scope, receive, send_a))
        await active.wait()
        await guard(scope, receive, send_b)
        assert sent_b[0]["status"] == 429
        release.set()
        await first
        assert sent_a[0]["status"] == 200

    asyncio.run(scenario())
