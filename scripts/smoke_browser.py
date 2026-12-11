"""Real browser E2E: all model profiles, exports, batch, video, layout and network privacy."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def smoke(executable=None, screenshot_dir=None):
    handler = functools.partial(QuietHandler, directory=ROOT / "dist")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{server.server_port}/"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=executable,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                ],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1050}, accept_downloads=True)
            page = context.new_page()
            errors = []
            network = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("request", lambda request: network.append((request.method, request.url)))
            page.on(
                "console",
                lambda msg: print(f"Browser {msg.type}: {msg.text[:300]}", flush=True)
                if msg.type in ("error", "warning")
                else None,
            )
            page.goto(root, wait_until="domcontentloaded")
            expect(page.locator("#run")).to_be_enabled(timeout=30000)
            assert page.locator("#source-label").inner_text() == "Coffee.jpg"

            def result_ready():
                expect(page.locator("#run")).to_be_enabled(timeout=195000)
                text = page.locator("#run-status").inner_text()
                assert page.locator("#export-json").is_enabled(), (
                    text,
                    page.locator("#global-message").inner_text(),
                )
                return text

            for model in ("yolox-s", "nanodet-plus", "yolox-s-int8"):
                page.locator("#model-select").select_option(model)
                page.locator("[data-sample=chelsea]").click()
                expect(page.locator("#source-label")).to_have_text("Chelsea.jpg", timeout=30000)
                expect(page.locator("#run")).to_be_enabled(timeout=30000)
                page.locator("#run").click()
                status = result_ready()
                assert "cat" in page.locator("#detection-table").inner_text().lower()
                with page.expect_download() as download:
                    page.locator("#export-json").click()
                result = json.loads(download.value.path().read_text())
                cats = [x for x in result["detections"] if x["label"] == "cat"]
                assert result["model"] == model and cats and cats[0]["confidence"] > 0.4
                assert result["width"] == 451 and result["height"] == 300
                for det in result["detections"]:
                    x1, y1, x2, y2 = det["box"]
                    assert 0 <= x1 < x2 <= 451 and 0 <= y1 < y2 <= 300
                print(f"PASS model {model}: {status}, cat {cats[0]['confidence']:.3f}", flush=True)
                if model == "yolox-s":
                    for button, suffix in (("export-csv", ".csv"), ("export-png", ".png")):
                        with page.expect_download() as dl:
                            page.locator("#" + button).click()
                        assert dl.value.suggested_filename.endswith(suffix)
                        assert dl.value.path().stat().st_size > 0
                    if screenshot_dir:
                        page.evaluate("window.scrollTo(0, 0)")
                        page.screenshot(path=str(screenshot_dir / "desktop.png"), full_page=True)

            # Real batch using the fast model and two authoritative samples.
            page.locator("#model-select").select_option("nanodet-plus")
            page.locator("#file-input").set_input_files(
                [str(ROOT / "web/samples/coffee.jpg"), str(ROOT / "web/samples/chelsea.jpg")]
            )
            expect(page.locator("#run-batch")).to_be_enabled(timeout=20000)
            page.locator("#run-batch").click()
            expect(page.locator("#run-batch")).to_be_enabled(timeout=195000)
            assert "2/2 succeeded" in page.locator("#run-status").inner_text()
            with page.expect_download() as batch:
                page.locator("#export-json").click()
            assert all(i["status"] == "ok" for i in json.loads(batch.value.path().read_text())["items"])
            print("PASS batch and data exports", flush=True)

            # The batch report must remain exportable when the selected item failed.
            page.locator("#file-input").set_input_files(
                [
                    {
                        "name": "valid.jpg",
                        "mimeType": "image/jpeg",
                        "buffer": (ROOT / "web/samples/chelsea.jpg").read_bytes(),
                    },
                    {"name": "invalid.png", "mimeType": "image/png", "buffer": b"invalid"},
                ]
            )
            expect(page.locator("#run-batch")).to_be_enabled(timeout=20000)
            page.locator("#run-batch").click()
            expect(page.locator("#run-batch")).to_be_enabled(timeout=195000)
            assert "1/2 succeeded" in page.locator("#run-status").inner_text()
            page.locator("#queue button").nth(1).click()
            expect(page.locator("#global-message.error")).to_be_visible(timeout=20000)
            expect(page.locator("#export-json")).to_be_enabled(timeout=20000)
            with page.expect_download() as mixed:
                page.locator("#export-json").click()
            records = json.loads(mixed.value.path().read_text())["items"]
            assert [i["status"] for i in records] == ["ok", "error"]
            assert records[1]["error_stage"] == "decode"
            print("PASS mixed batch, retained error and partial export", flush=True)

            page.locator("#file-input").set_input_files(
                {"name": "bad.png", "mimeType": "image/png", "buffer": b"<invalid image>"}
            )
            expect(page.locator("#global-message.error")).to_be_visible(timeout=20000)
            assert page.locator("#run").is_disabled()
            print("PASS malformed image rejection", flush=True)

            # Real video file sampled through the same worker. No camera or microphone data is captured.
            if shutil.which("ffmpeg"):
                with tempfile.TemporaryDirectory() as tmp:
                    clip = Path(tmp) / "sample.webm"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-loop",
                            "1",
                            "-i",
                            str(ROOT / "web/samples/coffee.jpg"),
                            "-t",
                            "3",
                            "-vf",
                            "scale=600:400",
                            "-c:v",
                            "libvpx",
                            "-b:v",
                            "300k",
                            str(clip),
                        ],
                        check=True,
                        timeout=30,
                    )
                    page.locator("[data-mode=video]").click()
                    page.locator("#video-file").set_input_files(str(clip))
                    expect(page.locator("#run")).to_be_enabled(timeout=20000)
                    page.locator("#run").click()
                    expect(page.locator("#run")).to_be_enabled(timeout=195000)
                    assert int(page.locator("#kpi-confidence").inner_text()) >= 1
                    print("PASS local video frame sampling", flush=True)
            else:
                print("SKIP video fixture: ffmpeg not installed", flush=True)

            # Chromium's synthetic camera, not a user's physical camera.
            page.locator("[data-mode=camera]").click()
            page.locator("#camera-start").click()
            expect(page.locator("#run")).to_be_enabled(timeout=20000)
            page.locator("#run").click()
            expect(page.locator("#kpi-confidence")).not_to_have_text("0", timeout=195000)
            page.locator("#camera-stop").click()
            assert page.locator("#run").is_disabled()
            assert page.locator("#camera-stop").is_disabled()
            print("PASS synthetic camera lifecycle", flush=True)

            page.locator("[data-view=lab]").click()
            page.locator("#benchmark-run").click()
            expect(page.locator("#benchmark-run")).to_be_enabled(timeout=420000)
            rows = page.locator("#benchmark-table tr")
            assert rows.count() == 3
            assert all("Measured" in row.inner_text() for row in rows.all())
            print("PASS real browser benchmark", flush=True)
            if screenshot_dir:
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(screenshot_dir / "lab.png"), full_page=True)
            page.locator("[data-view=studio]").click()
            page.locator("[data-mode=images]").click()
            page.locator("[data-sample=coffee]").click()
            expect(page.locator("#run")).to_be_enabled(timeout=30000)
            for width in (390, 320):
                page.set_viewport_size({"width": width, "height": 844})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            if screenshot_dir:
                page.set_viewport_size({"width": 390, "height": 844})
                page.screenshot(path=str(screenshot_dir / "mobile.png"), full_page=True)
            assert not errors, errors
            assert all(method == "GET" for method, _ in network), network
            assert all(url.startswith((root, "blob:", "data:")) for _, url in network), network
            print("PASS responsive 320/390px and no external/media network requests", flush=True)
            context.close()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", default=os.getenv("VF_BROWSER_EXECUTABLE"))
    parser.add_argument("--screenshots", type=Path)
    opts = parser.parse_args()
    if opts.screenshots:
        opts.screenshots.mkdir(parents=True, exist_ok=True)
    smoke(
        opts.executable or shutil.which("google-chrome") or shutil.which("google-chrome-stable"),
        opts.screenshots,
    )
