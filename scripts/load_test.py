"""Repeatable, loopback-only API load smoke test with explicit backpressure metrics."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import httpx
import numpy as np


async def run(url, path, model, requests, concurrency, key):
    raw = path.read_bytes()
    headers = {"X-API-Key": key} if key else {}
    async with httpx.AsyncClient(
        base_url=url,
        headers=headers,
        timeout=25.0,
        trust_env=False,  # Loopback only; never send test images or keys through a proxy.
        limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
    ) as client:
        ready = await client.get("/health/ready")
        ready.raise_for_status()
        payload = {"image": (path.name, raw, "image/jpeg")}
        warmup = await client.post("/v1/detect", files=payload, data={"model": model})
        warmup.raise_for_status()
        limiter = asyncio.Semaphore(concurrency)

        async def request():
            async with limiter:
                t = perf_counter()
                response = await client.post("/v1/detect", files=payload, data={"model": model})
                elapsed = (perf_counter() - t) * 1000
                if response.status_code == 200:
                    assert response.json()["model"] == model
                return response.status_code, elapsed

        start = perf_counter()
        results = await asyncio.gather(*(request() for _ in range(requests)))
        seconds = perf_counter() - start
        successful = [ms for code, ms in results if code == 200]
        statuses = Counter(str(code) for code, _ in results)
        return {
            "concurrent_clients": concurrency,
            "requests": requests,
            "status_counts": dict(statuses),
            "wall_seconds": round(seconds, 3),
            "successful_requests_per_second": round(len(successful) / seconds, 3),
            "successful_p50_ms": round(float(np.percentile(successful, 50)), 3) if successful else None,
            "successful_p95_ms": round(float(np.percentile(successful, 95)), 3) if successful else None,
            "provider": ready.json()["provider"],
        }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--image", type=Path, default=Path("web/samples/coffee.jpg"))
    p.add_argument("--requests", type=int, default=40)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 8])
    p.add_argument("--model", default="nanodet-plus")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    parsed = urlparse(args.url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        p.error("This tool tests only a local loopback API")
    if not 1 <= args.requests <= 500 or any(not 1 <= c <= 32 for c in args.concurrency):
        p.error("Bounded test: 1–500 requests, 1–32 concurrent clients")
    key = os.getenv("VF_API_KEY", "")
    reports = [await run(args.url, args.image, args.model, args.requests, c, key) for c in args.concurrency]
    result = {
        "schema_version": 1,
        "model": args.model,
        "method": "Local HTTP requests; no automatic retries",
        "scenarios": reports,
    }
    output = json.dumps(result, indent=2) + "\n"
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    if any(not r["status_counts"].get("200") or set(r["status_counts"]) - {"200", "429"} for r in reports):
        raise SystemExit("Unexpected response distribution in load test")


if __name__ == "__main__":
    asyncio.run(main())
