"""ORT session lifecycle; one independent, bounded cache per service process."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import onnxruntime as ort
from PIL import Image

from .catalog import DEFAULT_MODEL, MODELS, ModelError, model_path, model_spec, verify
from .processing import decode_image, postprocess, preprocess


class Engine:
    def __init__(
        self,
        *,
        directory: Path | None = None,
        provider: str | None = None,
        enabled: tuple[str, ...] | None = None,
        cache_size: int | None = None,
        threads: int | None = None,
    ):
        self.directory = directory
        self.provider = provider or os.getenv("VF_PROVIDER", "CPUExecutionProvider")
        if self.provider not in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            raise ModelError("VF_PROVIDER must be CPUExecutionProvider or CUDAExecutionProvider")
        if self.provider not in ort.get_available_providers():
            raise ModelError(f"Requested provider unavailable: {self.provider}")
        self.enabled = enabled or tuple(os.getenv("VF_MODEL_IDS", ",".join(MODELS)).split(","))
        if not self.enabled or any(m not in MODELS for m in self.enabled):
            raise ModelError("VF_MODEL_IDS contains unknown models")
        self.default = os.getenv("VF_DEFAULT_MODEL", DEFAULT_MODEL)
        if self.default not in self.enabled:
            self.default = self.enabled[0]
        self.cache_size = cache_size or int(os.getenv("VF_CACHE_SESSIONS", "1"))
        self.threads = threads or int(os.getenv("VF_ORT_THREADS", "2"))
        if not (1 <= self.cache_size <= 3 and 1 <= self.threads <= 16):
            raise ModelError("Session cache or thread limit outside supported range")
        self._sessions: OrderedDict[str, ort.InferenceSession] = OrderedDict()
        self._lock = threading.Lock()

    def get_session(self, model_id: str) -> ort.InferenceSession:
        if model_id not in self.enabled:
            raise ModelError("Model not enabled")
        with self._lock:
            if model_id in self._sessions:
                self._sessions.move_to_end(model_id)
                return self._sessions[model_id]
            spec = model_spec(model_id)
            path = model_path(model_id, self.directory)
            if not verify(path, spec):
                raise ModelError(
                    f"Missing or unverified artifact: {model_id}; run visionforge models fetch"
                )
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.log_severity_level = 3
            providers = [self.provider]
            if self.provider == "CUDAExecutionProvider":
                providers.append("CPUExecutionProvider")
            try:
                session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            except Exception as exc:
                raise ModelError(f"Could not initialize verified artifact: {model_id}") from exc
            if self.provider not in session.get_providers():
                raise ModelError("Requested execution provider was not initialized")
            inputs = session.get_inputs()
            if len(inputs) != 1 or inputs[0].name != spec["input_name"]:
                raise ModelError("Model input signature differs from registry")
            while len(self._sessions) >= self.cache_size:
                self._sessions.popitem(last=False)
            self._sessions[model_id] = session
            return session

    def list_models(self) -> list[dict]:
        with self._lock:
            loaded = set(self._sessions)
        return [
            {
                **model_spec(m),
                "artifact": "loaded"
                if m in loaded
                else "present"
                if model_path(m, self.directory).is_file()
                else "missing",
            }
            for m in self.enabled
        ]

    def detect(
        self,
        image: Image.Image,
        model_id: str | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        max_detections: int = 100,
    ) -> dict:
        model_id = model_id or self.default
        spec = model_spec(model_id)
        session = self.get_session(model_id)
        confidence = spec["confidence"] if confidence is None else confidence
        iou = spec["iou"] if iou is None else iou
        start = perf_counter()
        data, transform = preprocess(image, spec)
        pre_end = perf_counter()
        names = [x.name for x in session.get_outputs()]
        raw = dict(zip(names, session.run(names, {spec["input_name"]: data}), strict=True))
        inf_end = perf_counter()
        detections = postprocess(raw, spec, transform, confidence, iou, max_detections)
        end = perf_counter()
        return {
            "schema_version": 1,
            "model": model_id,
            "model_version": spec["version"],
            "model_sha256": spec["sha256"],
            "provider": self.provider,
            "width": transform.width,
            "height": transform.height,
            "confidence_threshold": confidence,
            "iou_threshold": iou,
            "max_detections": max_detections,
            "detections": detections,
            "timings_ms": {
                "preprocess": round((pre_end - start) * 1000, 3),
                "inference": round((inf_end - pre_end) * 1000, 3),
                "postprocess": round((end - inf_end) * 1000, 3),
                "total": round((end - start) * 1000, 3),
            },
        }

    def detect_bytes(self, data: bytes, **kwargs) -> dict:
        with decode_image(data) as image:
            return self.detect(image, **kwargs)
