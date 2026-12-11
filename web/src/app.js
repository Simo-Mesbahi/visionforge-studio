import { letterbox, quantile } from "./detector-core.js";
import { decodeStill, MAX_IMAGE_BYTES, MAX_BATCH_BYTES } from "./media.js";

const $ = (id) => document.getElementById(id);
const state = {
  catalog: null,
  models: new Map(),
  mode: "images",
  view: "studio",
  sources: [],
  index: -1,
  image: null,
  frame: null,
  mediaResult: null,
  stream: null,
  videoUrl: null,
  decodeToken: 0,
  mediaToken: 0,
  busy: false,
  kind: null,
  token: 0,
  worker: null,
  pending: null,
  nextId: 0,
  frames: 0,
  benchmark: null,
};
const preview = $("preview"),
  video = $("media");
const sampleNames = { coffee: "Coffee.jpg", chelsea: "Chelsea.jpg", astronaut: "Astronaut.jpg" };
const fmt = (n) => (Number.isFinite(n) ? Number(n).toFixed(1) : "—");
const size = (n) => (n / 1e6).toFixed(1) + " MB";
const currentSpec = () => state.models.get($("model-select").value);
const currentResult = () =>
  state.mode === "images" ? state.sources[state.index]?.result : state.mediaResult;
const source = () => (state.mode === "images" ? state.image : state.frame);
const labelFor = (id) => state.models.get(id)?.label || id;
const settings = () => ({
  confidence: Number($("confidence").value),
  iou: Number($("nms").value),
  maxDetections: Number($("max-det").value),
});

function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function hide(id, value) {
  $(id).classList.toggle("hidden", !!value);
}
function announce(message, error = false) {
  const box = $("global-message");
  box.textContent = message || "";
  box.classList.toggle("hidden", !message);
  box.classList.toggle("error", error);
}
function status(message, progress = null) {
  $("run-status").textContent = message;
  if (progress !== null) $("progress").value = progress;
}
function tableRow(values) {
  const tr = element("tr");
  values.forEach((v) => tr.append(element("td", String(v))));
  return tr;
}
function emptyRow(parent, cols, text) {
  const td = element("td", text, "empty-cell");
  td.colSpan = cols;
  const tr = element("tr");
  tr.append(td);
  parent.replaceChildren(tr);
}
function classColor(id) {
  return `hsl(${(id * 137.5 + 165) % 360} 78% 51%)`;
}
function captured(media, max = 1280) {
  const w = media.videoWidth || media.width || media.naturalWidth;
  const h = media.videoHeight || media.height || media.naturalHeight;
  if (!w || !h) throw new Error("No decoded video frame available");
  const factor = Math.min(1, max / Math.max(w, h)),
    canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(w * factor));
  canvas.height = Math.max(1, Math.round(h * factor));
  const ctx = canvas.getContext("2d", { alpha: false });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(media, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function updateButtons() {
  const ready = !!state.catalog,
    has = !!source(),
    result = currentResult();
  $("run").disabled = !ready || !has || state.busy;
  $("run-batch").disabled = !ready || state.busy || state.sources.length < 2;
  hide("run-batch", state.mode !== "images" || state.sources.length < 2 || state.busy);
  hide("stop", !state.busy || state.kind === "benchmark");
  $("run-text").textContent =
    state.mode === "images" ? "Run detection" : state.mode === "video" ? "Analyze video" : "Analyze camera";
  for (const control of document.querySelectorAll(
    ".mode-button,.sample-button,.nav-button,#dropzone,#file-input,#model-select,#confidence,#nms,#max-det,#select-video,#camera-start,#video-file"
  ))
    control.disabled = state.busy || !ready;
  $("camera-start").disabled = state.busy || !!state.stream || !ready;
  $("camera-stop").disabled = !state.stream;
  $("seek").disabled =
    state.busy || state.mode !== "video" || !Number.isFinite(video.duration) || video.duration <= 0;
  $("benchmark-run").disabled = state.busy || !ready;
  $("benchmark-image").disabled = state.busy;
  hide("benchmark-stop", !(state.busy && state.kind === "benchmark"));
  $("benchmark-export").disabled = !state.benchmark?.length || state.busy;
  const batchExport =
    state.mode === "images" &&
    state.sources.length > 1 &&
    state.sources.some((item) => item.result || item.error);
  $("export-json").disabled = state.busy || (!result && !batchExport);
  for (const id of ["export-csv", "export-png"]) $(id).disabled = !result || state.busy;
  $("class-filter").disabled = !result;
  for (const b of $("queue").querySelectorAll("button")) b.disabled = state.busy;
}
function setBusy(kind) {
  state.busy = true;
  state.kind = kind;
  state.token++;
  announce("");
  updateButtons();
  return state.token;
}
function endBusy(token) {
  if (token !== state.token) return;
  state.busy = false;
  state.kind = null;
  updateButtons();
}
function terminateWorker(reason = "Analysis cancelled") {
  if (state.pending) {
    clearTimeout(state.pending.timer);
    state.pending.reject(new Error(reason));
    state.pending = null;
  }
  state.worker?.terminate();
  state.worker = null;
}
function cancel(message = "Analysis stopped. Completed results are retained.") {
  if (!state.busy) return;
  state.token++;
  state.busy = false;
  state.kind = null;
  terminateWorker();
  video.pause();
  status(message, 0);
  $("benchmark-status").textContent = message;
  updateButtons();
}
function worker() {
  if (state.worker) return state.worker;
  const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  w.addEventListener("message", ({ data }) => {
    const pending = state.pending;
    if (!pending || pending.id !== data.id) return;
    if (data.type === "stage") {
      if (state.kind !== "stream") status(data.message, data.progress);
      if (state.kind === "benchmark")
        $("benchmark-status").textContent = labelFor(pending.model) + ": " + data.message;
      return;
    }
    clearTimeout(pending.timer);
    state.pending = null;
    if (data.type === "result") pending.resolve(data.result);
    else pending.reject(new Error(data.message || "Inference failed"));
  });
  w.addEventListener("error", () =>
    terminateWorker("Inference worker failed to initialize. Reload or try a different model.")
  );
  w.addEventListener("messageerror", () => terminateWorker("Inference worker could not read the response."));
  state.worker = w;
  return w;
}
async function infer(image, spec, opts) {
  if (state.pending) throw new Error("An inference is already in progress");
  const start = performance.now(),
    w = image.width || image.naturalWidth,
    h = image.height || image.naturalHeight;
  const tf = letterbox(w, h, spec),
    canvas = document.createElement("canvas"),
    s = spec.input_size;
  canvas.width = canvas.height = s;
  const ctx = canvas.getContext("2d", { willReadFrequently: true, alpha: false });
  const pad = spec.preprocess.padding;
  ctx.fillStyle = `rgb(${pad},${pad},${pad})`;
  ctx.fillRect(0, 0, s, s);
  ctx.fillStyle = "#fff";
  ctx.fillRect(tf.left, tf.top, tf.resized_w, tf.resized_h);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(image, tf.left, tf.top, tf.resized_w, tf.resized_h);
  const data = ctx.getImageData(0, 0, s, s).data,
    prep = performance.now() - start;
  const id = ++state.nextId;
  const runtime = worker();
  const result = await new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => terminateWorker("Inference exceeded 180 seconds; retry on a faster model"),
      180000
    );
    state.pending = { id, model: spec.id, resolve, reject, timer };
    try {
      runtime.postMessage(
        { id, spec, classes: state.catalog.classes, rgba: data.buffer, transform: tf, ...opts },
        [data.buffer]
      );
    } catch (error) {
      clearTimeout(timer);
      state.pending = null;
      reject(error);
    }
  });
  result.timings_ms.preprocess += prep;
  result.timings_ms.total += prep;
  for (const k of Object.keys(result.timings_ms))
    result.timings_ms[k] = Math.round(result.timings_ms[k] * 1000) / 1000;
  return result;
}

function renderQueue() {
  const q = $("queue");
  q.replaceChildren();
  state.sources.forEach((item, i) => {
    const b = element("button", undefined, "queue-item" + (state.index === i ? " selected" : ""));
    b.type = "button";
    b.setAttribute("aria-pressed", String(state.index === i));
    b.append(
      element("span", item.name),
      element("span", item.error ? "Error" : item.result ? item.result.detections.length + " found" : "Ready")
    );
    b.title = item.error || item.name;
    b.disabled = state.busy;
    b.addEventListener("click", () => selectIndex(i));
    q.append(b);
  });
  document
    .querySelectorAll(".sample-button")
    .forEach((b) => b.classList.toggle("selected", state.sources[state.index]?.sample === b.dataset.sample));
}
function closeImage() {
  state.image?.close?.();
  state.image = null;
}
async function selectIndex(i, { quiet = false } = {}) {
  const t = ++state.decodeToken;
  closeImage();
  state.index = i;
  const item = state.sources[i];
  renderQueue();
  renderResults();
  updateButtons();
  if (!item) return false;
  try {
    const bitmap = await decodeStill(item.file);
    if (t !== state.decodeToken) {
      bitmap.close?.();
      return false;
    }
    state.image = bitmap;
    if (item.errorStage === "decode") {
      item.error = null;
      item.errorStage = null;
    }
    if (!quiet) announce(item.error || "", !!item.error);
    status(
      item.result ? "Loaded previous result." : "Image ready. Run detection when ready.",
      item.result ? 100 : 0
    );
    renderQueue();
    renderResults();
    updateButtons();
    return true;
  } catch (error) {
    if (t !== state.decodeToken) return false;
    item.error = String(error.message || error);
    item.errorStage = "decode";
    item.result = null;
    if (!quiet) announce(item.error, true);
    renderQueue();
    renderResults();
    updateButtons();
    return false;
  }
}
async function chooseFiles(files) {
  if (state.busy) return;
  if (files.length < 1 || files.length > 8) {
    announce("Choose 1–8 images per batch.", true);
    return;
  }
  if (
    files.some((f) => !f.size || f.size > MAX_IMAGE_BYTES) ||
    files.reduce((s, f) => s + f.size, 0) > MAX_BATCH_BYTES
  ) {
    announce("Image budget: 12 MiB per image and 48 MiB per batch.", true);
    return;
  }
  state.sources = files.map((file) => ({ file, name: file.name, result: null, error: null }));
  await selectIndex(0);
}
async function sampleBlob(name) {
  if (!sampleNames[name]) throw new Error("Unknown sample");
  const response = await fetch(new URL("../samples/" + name + ".jpg", import.meta.url));
  if (!response.ok) throw new Error("Sample download failed");
  return new File([await response.blob()], sampleNames[name], { type: "image/jpeg" });
}
async function chooseSample(name) {
  if (state.busy) return;
  const t = ++state.decodeToken;
  try {
    const file = await sampleBlob(name);
    if (t !== state.decodeToken || state.mode !== "images") return;
    state.sources = [{ file, name: file.name, sample: name, result: null, error: null }];
    await selectIndex(0);
  } catch (error) {
    if (t === state.decodeToken) announce(error.message, true);
  }
}
function stopMedia() {
  state.mediaToken++;
  video.pause();
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = null;
  state.frame = null;
  state.mediaResult = null;
  state.frames = 0;
  $("video-name").textContent = "No video selected.";
  $("video-time").textContent = "0:00";
  $("seek").value = 0;
}
function changeMode(mode) {
  if (state.busy || mode === state.mode) return;
  state.decodeToken++;
  closeImage();
  stopMedia();
  state.sources = [];
  state.index = -1;
  state.mode = mode;
  document.querySelectorAll(".mode-button").forEach((b) => {
    const active = b.dataset.mode === mode;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
  hide("image-input", mode !== "images");
  hide("video-input", mode !== "video");
  hide("camera-input", mode !== "camera");
  announce("");
  status(
    mode === "images"
      ? "Select a sample or image."
      : mode === "video"
        ? "Choose a local video."
        : "Enable your camera to start.",
    0
  );
  renderQueue();
  renderResults();
  updateButtons();
}
function waitMedia(event, timeout = 15000) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      video.removeEventListener(event, ok);
      video.removeEventListener("error", bad);
    };
    const ok = () => {
        cleanup();
        resolve();
      },
      bad = () => {
        cleanup();
        reject(new Error("This media could not be decoded by your browser."));
      };
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error("Media decoding timed out."));
    }, timeout);
    video.addEventListener(event, ok, { once: true });
    video.addEventListener("error", bad, { once: true });
  });
}
async function chooseVideo(file) {
  if (!file || state.busy) return;
  if (
    file.size > 100 * 1024 * 1024 ||
    !file.size ||
    !["video/mp4", "video/webm", "video/quicktime", ""].includes(file.type)
  ) {
    announce("Choose a supported MP4, WebM or MOV video under 100 MiB.", true);
    return;
  }
  stopMedia();
  const t = state.mediaToken;
  try {
    state.videoUrl = URL.createObjectURL(file);
    const waiting = waitMedia("loadeddata");
    video.src = state.videoUrl;
    video.preload = "auto";
    video.load();
    await waiting;
    if (t !== state.mediaToken) return;
    if (!Number.isFinite(video.duration) || video.duration <= 0 || !video.videoWidth)
      throw new Error("Video metadata is invalid.");
    state.frame = captured(video);
    $("video-name").textContent = file.name;
    announce("");
    status("Video loaded. Analyze sampled frames or seek first.", 0);
    renderResults();
    updateButtons();
  } catch (error) {
    if (t === state.mediaToken) {
      stopMedia();
      announce(error.message, true);
      renderResults();
      updateButtons();
    }
  }
}
async function startCamera() {
  if (state.busy || state.stream) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    announce("Camera access requires a supported browser and secure HTTPS.", true);
    return;
  }
  const t = ++state.mediaToken;
  $("camera-start").disabled = true;
  status("Waiting for camera permission.", 0);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    if (state.mode !== "camera" || t !== state.mediaToken) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    state.stream = stream;
    const waiting = waitMedia("loadeddata");
    video.srcObject = stream;
    await Promise.all([video.play(), waiting]);
    if (t !== state.mediaToken) return;
    state.frame = captured(video);
    announce("");
    status("Camera active. Start local frame analysis.", 0);
    for (const track of stream.getVideoTracks())
      track.addEventListener("ended", () => {
        if (state.stream === stream) {
          cancel("Camera disconnected.");
          stopMedia();
          renderResults();
          updateButtons();
        }
      });
    renderResults();
    updateButtons();
  } catch (error) {
    if (t === state.mediaToken) {
      stopMedia();
      announce("Camera unavailable: " + (error.message || "permission denied"), true);
      renderResults();
      updateButtons();
    }
  }
}
function renderCanvas() {
  const img = source(),
    result = currentResult();
  hide("preview", !img);
  hide("empty-preview", !!img);
  hide("preview-badge", !img);
  if (!img) {
    $("resolution").textContent = "No media loaded";
    $("source-label").textContent = "Choose a source";
    return;
  }
  const w = img.width || img.naturalWidth,
    h = img.height || img.naturalHeight;
  const scale = Math.min(1, 1600 / Math.max(w, h));
  preview.width = Math.max(1, Math.round(w * scale));
  preview.height = Math.max(1, Math.round(h * scale));
  const ctx = preview.getContext("2d", { alpha: false });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, preview.width, preview.height);
  ctx.drawImage(img, 0, 0, preview.width, preview.height);
  const filter = $("class-filter").value,
    showBoxes = $("show-boxes").checked,
    showLabels = $("show-labels").checked;
  if (result) {
    const sx = preview.width / result.width,
      sy = preview.height / result.height;
    const font = Math.max(13, Math.round(Math.max(preview.width, preview.height) / 43));
    ctx.font = `600 ${font}px sans-serif`;
    ctx.lineWidth = Math.max(2, Math.round(font / 7));
    ctx.textBaseline = "top";
    for (const d of result.detections) {
      if (filter !== "all" && String(d.class_id) !== filter) continue;
      let [x1, y1, x2, y2] = d.box;
      x1 *= sx;
      x2 *= sx;
      y1 *= sy;
      y2 *= sy;
      const color = classColor(d.class_id);
      if (showBoxes) {
        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
      if (showLabels) {
        const label = d.label + " " + Math.round(d.confidence * 100) + "%";
        const width = Math.min(preview.width, ctx.measureText(label).width + 12),
          bh = font + 8;
        const bx = Math.max(0, Math.min(x1, preview.width - width)),
          by = Math.max(0, Math.min(y1 - bh, preview.height - bh));
        ctx.fillStyle = "#102a36";
        ctx.fillRect(bx, by, width, bh);
        ctx.fillStyle = color;
        ctx.fillRect(bx, by, 3, bh);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, bx + 6, by + 4, width - 9);
      }
    }
  }
  $("resolution").textContent = `${w} × ${h} px` + (state.mode === "images" ? "" : " · sampled frame");
  $("source-label").textContent =
    state.mode === "images"
      ? state.sources[state.index]?.name || "Image"
      : state.mode === "video"
        ? $("video-name").textContent
        : "Local camera";
  $("preview-badge").textContent = result ? result.detections.length + " DETECTIONS" : "READY";
}
function renderResults() {
  const r = currentResult(),
    detections = r?.detections || [];
  const filter = $("class-filter");
  const old = filter.value;
  filter.replaceChildren(new Option("All classes", "all"));
  const counts = new Map();
  for (const det of detections) counts.set(det.class_id, (counts.get(det.class_id) || 0) + 1);
  for (const id of [...counts.keys()].sort((a, b) =>
    state.catalog.classes[a].localeCompare(state.catalog.classes[b])
  ))
    filter.add(new Option(state.catalog.classes[id], id));
  filter.value = [...filter.options].some((o) => o.value === old) ? old : "all";
  $("class-distribution").replaceChildren(
    ...[...counts.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([id, count]) => element("span", state.catalog.classes[id] + " · " + count, "class-chip"))
  );
  $("kpi-count").textContent = r ? detections.length : "—";
  $("kpi-classes").textContent = r ? `${counts.size} distinct classes` : "Across 80 classes";
  $("kpi-infer").textContent = r ? fmt(r.timings_ms.inference) + " ms" : "—";
  $("kpi-total").textContent = r ? fmt(r.timings_ms.total) + " ms" : "—";
  if (state.mode === "images") {
    $("kpi-four-label").textContent = "Mean confidence";
    $("kpi-confidence").textContent = detections.length
      ? ((detections.reduce((s, d) => s + d.confidence, 0) / detections.length) * 100).toFixed(1) + "%"
      : "—";
    $("kpi-four-caption").textContent = "Not an accuracy metric";
  } else {
    $("kpi-four-label").textContent = "Frames processed";
    $("kpi-confidence").textContent = state.frames;
    $("kpi-four-caption").textContent = "Latest analyzed frame shown";
  }
  if (r) {
    const opts = settings(),
      cfgChanged =
        r.model !== currentSpec()?.id ||
        Math.abs(r.confidence_threshold - opts.confidence) > 1e-6 ||
        Math.abs(r.iou_threshold - opts.iou) > 1e-6 ||
        r.max_detections !== opts.maxDetections;
    $("result-meta").textContent =
      labelFor(r.model) +
      " · " +
      r.provider +
      " · " +
      (cfgChanged ? "Previous settings; run again to update." : "Verified real inference.");
  } else $("result-meta").textContent = "Measurements appear after a successful run.";
  renderRows();
  renderCanvas();
  updateButtons();
}
function renderRows() {
  const r = currentResult(),
    filter = $("class-filter").value,
    all = r?.detections || [],
    rows = all.filter((d) => filter === "all" || String(d.class_id) === filter);
  const tbody = $("detection-table");
  if (!rows.length)
    emptyRow(tbody, 4, r ? "No detections meet the thresholds." : "Run detection to inspect the result.");
  else {
    tbody.replaceChildren();
    for (const d of rows) {
      const tr = tableRow([
        d.label,
        (d.confidence * 100).toFixed(1) + "%",
        d.box.map(Math.round).join(", "),
        ((((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) / (r.width * r.height)) * 100).toFixed(1) + "%",
      ]);
      tr.children[1].className = "conf-cell";
      tr.children[2].className = "box-code";
      tbody.append(tr);
    }
  }
  $("result-count").textContent = r ? `${rows.length} of ${all.length} detections` : "No detections yet";
}
function applySettings() {
  const spec = currentSpec();
  if (!spec) return;
  $("confidence").value = spec.confidence;
  $("nms").value = spec.iou;
  const det = $("model-detail");
  det.replaceChildren(
    element("strong", spec.profile),
    element(
      "span",
      spec.input_size + " × " + spec.input_size + " · " + spec.precision + " · " + size(spec.bytes)
    ),
    element(
      "span",
      spec.reported_coco_map === null
        ? "COCO mAP: not independently established for INT8"
        : `Upstream COCO mAP: ${spec.reported_coco_map}%`
    )
  );
  updateThresholds();
}
function updateThresholds() {
  $("confidence-value").textContent = Number($("confidence").value).toFixed(2);
  $("nms-value").textContent = Number($("nms").value).toFixed(2);
  renderResults();
}

async function runSingle() {
  if (state.busy || !source()) return;
  if (state.mode !== "images") {
    await runStream();
    return;
  }
  const token = setBusy("single"),
    item = state.sources[state.index];
  try {
    const opts = settings(),
      result = await infer(state.image, currentSpec(), opts);
    if (token !== state.token) return;
    item.result = { ...result, max_detections: opts.maxDetections, source: item.name };
    item.error = null;
    item.errorStage = null;
    status(`Complete · ${result.detections.length} objects · ${fmt(result.timings_ms.total)} ms`, 100);
    renderQueue();
    renderResults();
  } catch (error) {
    if (token === state.token) {
      item.error = error.message;
      item.errorStage = "inference";
      announce(error.message, true);
      status("Inference failed. Try again or choose another model.", 0);
      renderQueue();
    }
  } finally {
    endBusy(token);
  }
}
async function runBatch() {
  if (state.busy || state.sources.length < 2) return;
  const token = setBusy("batch"),
    spec = currentSpec(),
    opts = settings();
  let success = 0;
  try {
    for (let i = 0; i < state.sources.length; i++) {
      if (token !== state.token) return;
      status(`Image ${i + 1} of ${state.sources.length}`, Math.round((i / state.sources.length) * 100));
      if (!(await selectIndex(i, { quiet: true }))) continue;
      if (token !== state.token) return;
      const item = state.sources[i];
      try {
        const result = await infer(state.image, spec, opts);
        if (token !== state.token) return;
        item.result = { ...result, max_detections: opts.maxDetections, source: item.name };
        item.error = null;
        item.errorStage = null;
        success++;
      } catch (error) {
        if (token !== state.token) return;
        item.error = error.message;
        item.errorStage = "inference";
        item.result = null;
      }
      renderQueue();
      renderResults();
    }
    if (token === state.token) {
      status(`Batch complete · ${success}/${state.sources.length} succeeded.`, 100);
      if (success !== state.sources.length)
        announce("Some images failed. Select an image in the queue to inspect its status.", true);
      if (success) {
        const first = state.sources.findIndex((i) => i.result);
        await selectIndex(first, { quiet: true });
      }
      status(`Batch complete · ${success}/${state.sources.length} succeeded.`, 100);
    }
  } finally {
    endBusy(token);
  }
}
async function runStream() {
  if (state.busy || !state.frame) return;
  const token = setBusy("stream"),
    spec = currentSpec(),
    opts = settings();
  state.frames = 0;
  if (state.mode === "video" && video.ended) video.currentTime = 0;
  try {
    await video.play();
    while (token === state.token && state.busy && !video.ended && video.readyState >= 2) {
      const started = performance.now(),
        frame = captured(video),
        seconds = Number.isFinite(video.currentTime) ? video.currentTime : 0;
      const result = await infer(frame, spec, opts);
      if (token !== state.token) return;
      state.frame = frame;
      state.mediaResult = {
        ...result,
        max_detections: opts.maxDetections,
        source: state.mode === "video" ? $("video-name").textContent : "camera frame",
        timestamp_seconds: Math.round(seconds * 1000) / 1000,
      };
      state.frames++;
      status(`Analyzed ${state.frames} frames · ${fmt(result.timings_ms.total)} ms latest`, 60);
      renderResults();
      if (video.ended) break;
      const wait = Math.max(0, 250 - (performance.now() - started));
      if (wait) await new Promise((resolve) => setTimeout(resolve, wait));
    }
    if (token === state.token) status(`Frame analysis complete · ${state.frames} frames.`, 100);
  } catch (error) {
    if (token === state.token) {
      announce(error.message, true);
      status("Frame analysis stopped.", 0);
    }
  } finally {
    if (token === state.token) {
      video.pause();
      endBusy(token);
    }
  }
}

function download(name, blob) {
  const url = URL.createObjectURL(blob),
    anchor = element("a");
  anchor.href = url;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function jsonDownload(name, value) {
  download(name, new Blob([JSON.stringify(value, null, 2) + "\n"], { type: "application/json" }));
}
function exportJson() {
  const r = currentResult();
  if (state.mode === "images" && state.sources.length > 1) {
    jsonDownload("visionforge-batch.json", {
      schema_version: 1,
      items: state.sources.map((i) => ({
        file: i.name,
        status: i.error ? "error" : i.result ? "ok" : "pending",
        result: i.result,
        error: i.error,
        error_stage: i.errorStage || null,
      })),
    });
  } else if (r) jsonDownload("visionforge-detections.json", r);
}
function csvExport() {
  const r = currentResult();
  if (!r) return;
  const lines = ["model,class_id,label,confidence,x_min,y_min,x_max,y_max,image_width,image_height"];
  for (const d of r.detections)
    lines.push(
      [
        r.model,
        d.class_id,
        '"' + d.label.replaceAll('"', '""') + '"',
        d.confidence,
        ...d.box,
        r.width,
        r.height,
      ].join(",")
    );
  download(
    "visionforge-detections.csv",
    new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" })
  );
}

function renderCards() {
  const parent = $("model-cards");
  parent.replaceChildren();
  for (const spec of state.catalog.models.filter((m) => m.browser)) {
    const card = element("article", undefined, "panel model-card");
    card.append(
      element("span", spec.precision + " / " + spec.architecture.toUpperCase(), "tag"),
      element("h3", spec.label),
      element("p", spec.profile)
    );
    const stats = element("div", undefined, "mini-stats");
    for (const [value, text] of [
      [size(spec.bytes), "Artifact size"],
      [spec.input_size + " px", "Input"],
      [spec.reported_coco_map === null ? "N/A" : spec.reported_coco_map + "%", "Upstream mAP"],
    ]) {
      const stat = element("div");
      stat.append(element("strong", value), element("span", text));
      stats.append(stat);
    }
    const link = element("a", "Model provenance ↗");
    link.href = spec.source;
    link.rel = "noopener noreferrer";
    link.target = "_blank";
    card.append(stats, link);
    parent.append(card);
  }
}
function renderBenchmark() {
  const table = $("benchmark-table"),
    bars = $("benchmark-bars"),
    rows = state.benchmark || [];
  table.replaceChildren();
  bars.replaceChildren();
  if (!rows.length) {
    emptyRow(table, 6, "Run a benchmark to compare actual measured latency.");
    return;
  }
  const max = Math.max(1, ...rows.filter((r) => r.status === "ok").map((r) => r.p50));
  for (const row of rows) {
    table.append(
      tableRow([
        labelFor(row.model),
        row.status === "ok" ? fmt(row.p50) + " ms" : "—",
        row.status === "ok" ? fmt(row.p95) + " ms" : "—",
        row.objects ?? "—",
        size(state.models.get(row.model).bytes),
        row.status === "ok" ? "Measured" : row.status + ": " + (row.error || ""),
      ])
    );
    if (row.status === "ok") {
      const line = element("div", undefined, "benchmark-bar"),
        bar = element("progress");
      bar.max = max;
      bar.value = row.p50;
      bar.setAttribute("aria-label", labelFor(row.model) + " median latency");
      line.append(element("span", labelFor(row.model)), bar, element("strong", fmt(row.p50) + " ms"));
      bars.append(line);
    }
  }
}
async function runBenchmark() {
  if (state.busy) return;
  const token = setBusy("benchmark");
  state.benchmark = [];
  renderBenchmark();
  let bitmap = null,
    owned = false;
  try {
    const choice = $("benchmark-image").value;
    if (choice === "current") {
      if (state.mode !== "images" || !state.image)
        throw new Error("Load an image in the studio or choose a sample.");
      bitmap = state.image;
    } else {
      bitmap = await decodeStill(await sampleBlob(choice));
      owned = true;
    }
    if (token !== state.token) return;
    for (const spec of state.catalog.models.filter((m) => m.browser)) {
      const opts = { confidence: spec.confidence, iou: spec.iou, maxDetections: 100 };
      try {
        $("benchmark-status").textContent = "Warm-up: " + spec.label;
        await infer(bitmap, spec, opts);
        if (token !== state.token) return;
        const times = [];
        let result;
        for (let i = 0; i < 3; i++) {
          if (token !== state.token) return;
          $("benchmark-status").textContent = `${spec.label}: measured run ${i + 1}/3`;
          result = await infer(bitmap, spec, opts);
          times.push(result.timings_ms.total);
        }
        if (token !== state.token) return;
        state.benchmark.push({
          status: "ok",
          model: spec.id,
          sha256: spec.sha256,
          provider: result.provider,
          p50: quantile(times, 0.5),
          p95: quantile(times, 0.95),
          samples_ms: times,
          objects: result.detections.length,
          source: choice,
        });
      } catch (error) {
        if (token !== state.token) return;
        state.benchmark.push({ status: "error", model: spec.id, error: error.message });
      }
      renderBenchmark();
    }
    if (token === state.token)
      $("benchmark-status").textContent = "Benchmark complete. Review measured results.";
  } catch (error) {
    if (token === state.token) {
      announce(error.message, true);
      $("benchmark-status").textContent = "Benchmark failed.";
    }
  } finally {
    if (owned) bitmap?.close?.();
    endBusy(token);
  }
}
async function loadReference() {
  try {
    const response = await fetch(new URL("../benchmark.json", import.meta.url));
    if (!response.ok) throw new Error("Reference not bundled");
    const r = await response.json();
    $("reference-env").textContent =
      `Python ${r.python} · ONNX Runtime ${r.onnxruntime} · ${r.machine} · ${r.threads} threads · ${r.provider}`;
    $("reference-table").replaceChildren(
      ...r.comparisons.map((c) =>
        tableRow([
          labelFor(c.model),
          fmt(c.total_p50_ms) + " ms",
          fmt(c.total_p95_ms) + " ms",
          fmt(c.inference_p50_ms) + " ms",
          r.image_count + " × " + r.runs_per_image,
        ])
      )
    );
  } catch {
    $("reference-env").textContent =
      "No reference artifact bundled in this build. Run the benchmark CLI to generate one.";
  }
}
function setView(view) {
  if (state.busy || view === state.view) return;
  if (state.stream) {
    stopMedia();
    renderResults();
  }
  state.view = view;
  for (const v of ["studio", "lab", "developers"]) hide("view-" + v, v !== view);
  document.querySelectorAll(".nav-button").forEach((b) => {
    const active = b.dataset.view === view;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  window.scrollTo({ top: 0, behavior: "auto" });
  announce("");
}

function bind() {
  document
    .querySelectorAll(".nav-button")
    .forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  document
    .querySelectorAll(".mode-button")
    .forEach((b) => b.addEventListener("click", () => changeMode(b.dataset.mode)));
  document
    .querySelectorAll(".sample-button")
    .forEach((b) => b.addEventListener("click", () => chooseSample(b.dataset.sample)));
  $("dropzone").addEventListener("click", () => $("file-input").click());
  for (const event of ["dragenter", "dragover"])
    $("dropzone").addEventListener(event, (e) => {
      e.preventDefault();
      if (!state.busy) $("dropzone").classList.add("dragover");
    });
  $("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
  $("dropzone").addEventListener("drop", (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("dragover");
    if (!state.busy) chooseFiles(Array.from(e.dataTransfer.files));
  });
  $("file-input").addEventListener("change", (e) => {
    chooseFiles(Array.from(e.target.files));
    e.target.value = "";
  });
  $("select-video").addEventListener("click", () => $("video-file").click());
  $("video-file").addEventListener("change", (e) => {
    chooseVideo(e.target.files[0]);
    e.target.value = "";
  });
  $("seek").addEventListener("input", () => {
    if (!state.busy && Number.isFinite(video.duration))
      video.currentTime = (Number($("seek").value) * video.duration) / 100;
  });
  video.addEventListener("seeked", () => {
    if (state.mode === "video" && !state.busy && video.readyState >= 2) {
      state.frame = captured(video);
      state.mediaResult = null;
      renderResults();
    }
  });
  video.addEventListener("timeupdate", () => {
    if (state.mode === "video" && Number.isFinite(video.duration) && video.duration > 0) {
      $("seek").value = (100 * video.currentTime) / video.duration;
      const t = Math.floor(video.currentTime);
      $("video-time").textContent = Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0");
    }
  });
  $("camera-start").addEventListener("click", startCamera);
  $("camera-stop").addEventListener("click", () => {
    cancel();
    stopMedia();
    renderResults();
    updateButtons();
    status("Camera disconnected.", 0);
  });
  $("model-select").addEventListener("change", applySettings);
  for (const id of ["confidence", "nms", "max-det"]) $(id).addEventListener("input", updateThresholds);
  $("class-filter").addEventListener("change", () => {
    renderRows();
    renderCanvas();
  });
  $("show-boxes").addEventListener("change", renderCanvas);
  $("show-labels").addEventListener("change", renderCanvas);
  $("run").addEventListener("click", runSingle);
  $("run-batch").addEventListener("click", runBatch);
  $("stop").addEventListener("click", () => cancel());
  $("export-json").addEventListener("click", exportJson);
  $("export-csv").addEventListener("click", csvExport);
  $("export-png").addEventListener("click", () =>
    preview.toBlob((blob) => {
      if (blob) download("visionforge-annotated.png", blob);
    }, "image/png")
  );
  $("benchmark-run").addEventListener("click", runBenchmark);
  $("benchmark-stop").addEventListener("click", () => cancel("Benchmark stopped."));
  $("benchmark-export").addEventListener("click", () =>
    jsonDownload("visionforge-benchmark.json", {
      schema_version: 1,
      warmup: 1,
      runs: 3,
      provider: "WASM / CPU",
      comparisons: state.benchmark,
    })
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && state.stream) {
      cancel("Camera stopped when page was hidden.");
      stopMedia();
      renderResults();
      updateButtons();
    } else if (document.hidden && state.kind === "stream") {
      cancel("Video analysis paused when page was hidden.");
    }
  });
  window.addEventListener("pagehide", () => {
    state.token++;
    terminateWorker();
    state.stream?.getTracks().forEach((t) => t.stop());
    if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
    closeImage();
  });
}

async function init() {
  bind();
  updateButtons();
  try {
    const response = await fetch(new URL("../models/catalog.json", import.meta.url));
    if (!response.ok) throw new Error("Model registry unavailable.");
    state.catalog = await response.json();
    if (state.catalog.schema_version !== 1 || state.catalog.classes.length !== 80)
      throw new Error("Unsupported model registry.");
    state.models = new Map(state.catalog.models.map((m) => [m.id, m]));
    for (const m of state.catalog.models.filter((m) => m.browser))
      $("model-select").add(new Option(m.label, m.id));
    $("model-select").value = state.catalog.default_model;
    applySettings();
    renderCards();
    loadReference();
    await chooseSample("coffee");
    updateButtons();
  } catch (error) {
    announce("Startup error: " + error.message, true);
    status("Unable to start. Please reload.", 0);
  }
}
init();
