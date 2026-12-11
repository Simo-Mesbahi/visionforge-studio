import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { decode, letterbox, toCHW, suppress, overlap, quantile } from "../../web/src/detector-core.js";
import { inspectImage } from "../../web/src/media.js";
const catalog = JSON.parse(readFileSync(new URL("../../src/visionforge/data/catalog.json", import.meta.url)));
const yolox = catalog.models.find((m) => m.id === "yolox-s"),
  nano = catalog.models.find((m) => m.id === "nanodet-plus");
test("letterbox correctly inverts top-left and center geometry", () => {
  assert.deepEqual(letterbox(100, 50, yolox), {
    width: 100,
    height: 50,
    resized_w: 640,
    resized_h: 320,
    left: 0,
    top: 0,
  });
  assert.deepEqual(letterbox(100, 50, nano), {
    width: 100,
    height: 50,
    resized_w: 416,
    resized_h: 208,
    left: 0,
    top: 104,
  });
});
test("RGB channel order and normalization", () => {
  const spec = { ...yolox, input_size: 1 };
  assert.deepEqual([...toCHW(new Uint8ClampedArray([12, 23, 34, 255]), spec)], [12, 23, 34]);
});
test("class-aware NMS, deterministic ranking and cap", () => {
  const a = { box: [0, 0, 10, 10], class_id: 1, confidence: 0.9 };
  const b = { box: [1, 1, 9, 9], class_id: 1, confidence: 0.8 };
  const c = { ...b, class_id: 2 };
  assert.equal(overlap(a.box, b.box), 0.64);
  assert.deepEqual(suppress([a, b, c], 0.5, 10), [a, c]);
  assert.deepEqual(suppress([a, b, c], 0.5, 1), [a]);
});
test("YOLOX decoded result agrees with Python fixture", () => {
  const spec = { ...yolox, input_size: 16, strides: [8] },
    p = new Float32Array(4 * 85);
  p.set([0.5, 0.5, Math.log(2), Math.log(2), 0.9]);
  p[5 + 15] = 0.8;
  const r = decode(
    { output: { data: p, dims: [1, 4, 85] } },
    spec,
    { width: 32, height: 16, resized_w: 16, resized_h: 8, left: 0, top: 0 },
    catalog.classes,
    0.4,
    0.45
  );
  assert.deepEqual(r, [{ class_id: 15, label: "cat", confidence: 0.72, box: [0, 0, 24, 16] }]);
});
test("NanoDet distribution decoding agrees with Python fixture", () => {
  const spec = { ...nano, input_size: 8, outputs: [{ scores: "score", boxes: "box", stride: 8 }] },
    scores = new Float32Array(80),
    box = new Float32Array(32).fill(-25);
  scores[15] = 0.8;
  for (const i of [1, 9, 17, 25]) box[i] = 25;
  const r = decode(
    { score: { data: scores, dims: [1, 1, 80] }, box: { data: box, dims: [1, 1, 32] } },
    spec,
    letterbox(16, 16, spec),
    catalog.classes,
    0.5,
    0.45
  );
  assert.deepEqual(r, [{ class_id: 15, label: "cat", confidence: 0.8, box: [0, 0, 16, 16] }]);
});
test("bad tensor shape and invalid thresholds rejected", () => {
  assert.throws(
    () => decode({}, yolox, letterbox(12, 12, yolox), catalog.classes, 0.5, 0.45),
    /tensor shape/
  );
  assert.throws(() => decode({}, yolox, {}, catalog.classes, NaN, 0.5), /settings/);
});
test("percentile uses linear interpolation", () => {
  assert.equal(quantile([10, 20, 30], 0.95), 29);
  assert.equal(quantile([], 1), null);
});
test("real JPEG header validates before decode", () => {
  const b = readFileSync(new URL("../../web/samples/chelsea.jpg", import.meta.url));
  assert.deepEqual(inspectImage(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), {
    width: 451,
    height: 300,
    format: "JPEG",
  });
  assert.throws(() => inspectImage(new Uint8Array(20).buffer), /Only JPEG/);
});
test("oversized PNG rejected before decoding", () => {
  const b = new Uint8Array(33);
  const d = new DataView(b.buffer);
  d.setUint32(0, 0x89504e47);
  d.setUint32(4, 0x0d0a1a0a);
  d.setUint32(8, 13);
  b.set([73, 72, 68, 82], 12);
  d.setUint32(16, 20000);
  d.setUint32(20, 20000);
  assert.throws(() => inspectImage(b.buffer), /pixel/);
});
