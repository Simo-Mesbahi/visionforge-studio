// No media leaves this Worker/browser. Only verified static assets are fetched.
import * as ort from "../vendor/ort.wasm.min.mjs";
import { decode, toCHW } from "./detector-core.js";

ort.env.logLevel = "error";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
let session = null,
  loaded = null,
  active = false;

async function sha256(buffer) {
  if (!self.crypto?.subtle)
    throw new Error("A secure HTTPS or localhost context is required to verify model weights");
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, "0")).join("");
}

async function modelSession(spec, id) {
  if (loaded === spec.id && session) return session;
  if (session) {
    await session.release();
    session = null;
    loaded = null;
  }
  self.postMessage({ id, type: "stage", message: "Downloading verified model", progress: 12 });
  // The URL is derived exclusively from the committed registry.
  const name = spec.file;
  if (!/^[a-z0-9_]+\.onnx$/.test(name)) throw new Error("Invalid model artifact name");
  const response = await fetch(new URL("../models/" + name, import.meta.url));
  if (!response.ok) throw new Error("Model asset unavailable (HTTP " + response.status + ")");
  const buffer = await response.arrayBuffer();
  if (buffer.byteLength !== spec.bytes || (await sha256(buffer)) !== spec.sha256)
    throw new Error("Model integrity check failed");
  self.postMessage({ id, type: "stage", message: "Initializing ONNX Runtime", progress: 40 });
  session = await ort.InferenceSession.create(new Uint8Array(buffer), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,
  });
  if (session.inputNames.length !== 1 || session.inputNames[0] !== spec.input_name) {
    await session.release();
    session = null;
    throw new Error("Model input signature mismatch");
  }
  loaded = spec.id;
  return session;
}

self.addEventListener("message", async ({ data }) => {
  const { id, spec, classes, rgba, transform, confidence, iou, maxDetections } = data;
  if (active) {
    self.postMessage({ id, type: "error", message: "Worker is busy" });
    return;
  }
  active = true;
  let input, outputs;
  try {
    const started = performance.now();
    const s = await modelSession(spec, id),
      ready = performance.now();
    self.postMessage({ id, type: "stage", message: "Running local inference", progress: 67 });
    input = new ort.Tensor("float32", toCHW(new Uint8ClampedArray(rgba), spec), [
      1,
      3,
      spec.input_size,
      spec.input_size,
    ]);
    const preEnd = performance.now();
    outputs = await s.run({ [spec.input_name]: input });
    const infEnd = performance.now();
    const detections = decode(outputs, spec, transform, classes, confidence, iou, maxDetections);
    const end = performance.now();
    self.postMessage({
      id,
      type: "result",
      result: {
        schema_version: 1,
        model: spec.id,
        model_version: spec.version,
        model_sha256: spec.sha256,
        provider: "WASM / CPU",
        width: transform.width,
        height: transform.height,
        confidence_threshold: confidence,
        iou_threshold: iou,
        detections,
        timings_ms: {
          model_load: ready - started,
          preprocess: preEnd - ready,
          inference: infEnd - preEnd,
          postprocess: end - infEnd,
          total: end - ready,
        },
      },
    });
  } catch (error) {
    self.postMessage({ id, type: "error", message: String(error?.message || error).slice(0, 320) });
  } finally {
    input?.dispose();
    if (outputs) for (const t of Object.values(outputs)) t.dispose();
    active = false;
  }
});
