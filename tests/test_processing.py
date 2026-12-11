from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from visionforge.catalog import CLASSES, MODELS
from visionforge.processing import ImageError, Transform, decode_image, nms, postprocess, preprocess


def test_image_decode_and_rgb(png):
    with decode_image(png) as image:
        assert image.size == (48, 32)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (10, 20, 30)


def test_animated_rejected():
    buf = io.BytesIO()
    a = Image.new("RGB", (10, 10), "red")
    b = Image.new("RGB", (10, 10), "blue")
    a.save(buf, format="PNG", save_all=True, append_images=[b])
    with pytest.raises(ImageError, match="Animated"):
        decode_image(buf.getvalue())


@pytest.mark.parametrize("data", [b"", b"unsafe text", b"\x00" * 15])
def test_invalid_file(data):
    with pytest.raises(ImageError):
        decode_image(data)


def test_exif_orientation():
    out = io.BytesIO()
    image = Image.new("RGB", (30, 12), "white")
    exif = image.getexif()
    exif[274] = 6
    image.save(out, format="JPEG", exif=exif)
    assert decode_image(out.getvalue()).size == (12, 30)


def test_alpha_is_composited():
    out = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 0)).save(out, format="PNG")
    assert decode_image(out.getvalue()).getpixel((0, 0)) == (255, 255, 255)


def test_yolox_letterbox_top_left():
    array, tf = preprocess(Image.new("RGB", (100, 50), (17, 27, 37)), MODELS["yolox-s"])
    assert array.shape == (1, 3, 640, 640)
    assert array.dtype == np.float32
    assert (tf.left, tf.top, tf.resized_h, tf.resized_w) == (0, 0, 320, 640)
    np.testing.assert_allclose(array[0, :, 0, 0], [17, 27, 37])
    np.testing.assert_allclose(array[0, :, 639, 639], [114, 114, 114])


def test_nanodet_letterbox_center_and_normalization():
    spec = MODELS["nanodet-plus"]
    array, tf = preprocess(Image.new("RGB", (100, 50), (100, 120, 140)), spec)
    assert array.shape == (1, 3, 416, 416)
    assert (tf.left, tf.top) == (0, 104)
    np.testing.assert_allclose(
        array[0, :, 104, 0],
        (np.array([100, 120, 140]) - spec["preprocess"]["mean"]) / spec["preprocess"]["std"],
        rtol=1e-5,
    )
    np.testing.assert_allclose(tf.original(np.array([[0, 104, 416, 312]])), [[0, 0, 100, 50]])


def test_nms_is_class_aware_and_capped():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 9, 9], [1, 1, 9, 9], [40, 40, 50, 50]])
    scores = np.array([0.9, 0.8, 0.75, 0.7])
    ids = np.array([1, 1, 2, 1])
    assert nms(boxes, scores, ids, 0.5, 10) == [0, 2, 3]
    assert nms(boxes, scores, ids, 0.5, 2) == [0, 2]


def test_yolox_decoding_clips_boxes_and_multiplies_scores():
    spec = {**MODELS["yolox-s"], "input_size": 16, "strides": [8]}
    raw = np.zeros((1, 4, 85), np.float32)
    raw[0, 0, :5] = [0.5, 0.5, np.log(2), np.log(2), 0.9]
    raw[0, 0, 5 + 15] = 0.8
    tf = Transform(32, 16, 16, 8, 0, 0)
    dets = postprocess({"output": raw}, spec, tf, 0.4, 0.45)
    assert len(dets) == 1
    assert dets[0]["label"] == CLASSES[15] == "cat"
    assert dets[0]["confidence"] == pytest.approx(0.72, abs=1e-5)
    assert dets[0]["box"] == pytest.approx([0, 0, 24, 16], abs=0.001)


def test_nanodet_dfl_decoding():
    spec = {
        **MODELS["nanodet-plus"],
        "input_size": 8,
        "outputs": [{"scores": "score", "boxes": "box", "stride": 8}],
    }
    cls = np.zeros((1, 1, 80), np.float32)
    cls[0, 0, 15] = 0.8
    raw = np.full((1, 1, 32), -25, np.float32)
    raw[0, 0, [1, 9, 17, 25]] = 25
    dets = postprocess({"score": cls, "box": raw}, spec, Transform(16, 16, 8, 8, 0, 0), 0.5, 0.45)
    assert dets[0]["box"] == [0, 0, 16, 16]
    assert dets[0]["label"] == "cat"


@pytest.mark.parametrize("conf,iou", [(0, 0.5), (float("nan"), 0.5), (0.5, 1), (0.5, float("inf"))])
def test_bad_thresholds(conf, iou):
    with pytest.raises(ValueError):
        postprocess({}, MODELS["yolox-s"], Transform(1, 1, 1, 1, 0, 0), conf, iou)
