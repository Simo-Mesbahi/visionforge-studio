"""Public response contracts, also rendered in OpenAPI."""

from typing import Literal

from pydantic import BaseModel, Field


class Detection(BaseModel):
    class_id: int = Field(ge=0, lt=80)
    label: str
    confidence: float = Field(ge=0, le=1)
    box: tuple[float, float, float, float] = Field(description="Original-image [x1,y1,x2,y2] pixels")


class Timings(BaseModel):
    preprocess: float
    inference: float
    postprocess: float
    total: float


class DetectionResult(BaseModel):
    schema_version: Literal[1]
    model: str
    model_version: str
    model_sha256: str
    provider: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    confidence_threshold: float
    iou_threshold: float
    max_detections: int
    detections: list[Detection]
    timings_ms: Timings


class BatchSuccess(BaseModel):
    index: int
    status: Literal["ok"]
    result: DetectionResult


class BatchError(BaseModel):
    index: int
    status: Literal["error"]
    code: int
    message: str


class BatchResponse(BaseModel):
    schema_version: Literal[1]
    items: list[BatchSuccess | BatchError]
    succeeded: int
