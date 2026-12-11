from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (48, 32), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()
