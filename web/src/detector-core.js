// Pure model adapters shared by the Worker and deterministic Node tests.
const CAP = 1500;

export function letterbox(width, height, spec) {
  if (width < 1 || height < 1 || !Number.isFinite(width + height))
    throw new Error("Invalid image dimensions");
  const size = spec.input_size;
  const scale = Math.min(size / width, size / height);
  const rw = Math.max(1, Math.floor(width * scale)),
    rh = Math.max(1, Math.floor(height * scale));
  return {
    width,
    height,
    resized_w: rw,
    resized_h: rh,
    left: spec.preprocess.placement === "center" ? Math.floor((size - rw) / 2) : 0,
    top: spec.preprocess.placement === "center" ? Math.floor((size - rh) / 2) : 0,
  };
}

export function toCHW(rgba, spec) {
  const pixels = spec.input_size ** 2;
  if (rgba.length !== pixels * 4) throw new Error("Unexpected input buffer size");
  const tensor = new Float32Array(pixels * 3);
  const { mean, std } = spec.preprocess;
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < pixels; i++) tensor[c * pixels + i] = (rgba[i * 4 + c] - mean[c]) / std[c];
  }
  return tensor;
}

function clip(t, lo, hi) {
  return Math.max(lo, Math.min(hi, t));
}
function restore(box, tf) {
  return [
    clip(((box[0] - tf.left) * tf.width) / tf.resized_w, 0, tf.width),
    clip(((box[1] - tf.top) * tf.height) / tf.resized_h, 0, tf.height),
    clip(((box[2] - tf.left) * tf.width) / tf.resized_w, 0, tf.width),
    clip(((box[3] - tf.top) * tf.height) / tf.resized_h, 0, tf.height),
  ];
}

export function overlap(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const area = (x) => Math.max(0, x[2] - x[0]) * Math.max(0, x[3] - x[1]);
  const union = area(a) + area(b) - inter;
  return union > 0 ? inter / union : 0;
}

export function suppress(candidates, iou, maxDetections = 100) {
  const ranked = candidates
    .slice()
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, CAP);
  const kept = [];
  for (const det of ranked) {
    if (!kept.some((k) => k.class_id === det.class_id && overlap(k.box, det.box) > iou)) {
      kept.push(det);
      if (kept.length >= maxDetections) break;
    }
  }
  return kept;
}

function bestClass(arr, offset, n) {
  let score = -Infinity,
    id = 0;
  for (let c = 0; c < n; c++)
    if (arr[offset + c] > score) {
      score = arr[offset + c];
      id = c;
    }
  return [id, score];
}

function expectation(logits, offset) {
  let max = -Infinity,
    sum = 0,
    weighted = 0;
  for (let i = 0; i < 8; i++) max = Math.max(max, logits[offset + i]);
  for (let i = 0; i < 8; i++) {
    const p = Math.exp(logits[offset + i] - max);
    sum += p;
    weighted += i * p;
  }
  return weighted / sum;
}

export function decode(outputs, spec, transform, classes, conf, iou, maxDetections = 100) {
  if (
    !Number.isFinite(conf) ||
    conf < 0.01 ||
    conf > 0.99 ||
    !Number.isFinite(iou) ||
    iou < 0.05 ||
    iou > 0.95 ||
    !Number.isInteger(maxDetections) ||
    maxDetections < 1 ||
    maxDetections > 300
  ) {
    throw new Error("Invalid detection settings");
  }
  const candidates = [];
  const add = (box, id, score) => {
    if (!Number.isFinite(score) || score < conf || score > 1.000001 || box.some((x) => !Number.isFinite(x)))
      return;
    const b = restore(box, transform);
    if (b[2] <= b[0] || b[3] <= b[1]) return;
    candidates.push({ class_id: id, label: classes[id], confidence: Math.min(1, score), box: b });
  };
  const n = classes.length;
  if (spec.architecture === "yolox") {
    const output = outputs[spec.output_name];
    const fields = 5 + n;
    const rows = spec.strides.reduce((v, s) => v + Math.floor(spec.input_size / s) ** 2, 0);
    if (!output || output.dims.join(",") !== `1,${rows},${fields}`)
      throw new Error("Unexpected YOLOX tensor shape");
    const p = output.data;
    let row = 0;
    for (const stride of spec.strides) {
      const grid = Math.floor(spec.input_size / stride);
      for (let y = 0; y < grid; y++)
        for (let x = 0; x < grid; x++, row++) {
          const j = row * fields,
            obj = p[j + 4];
          if (obj < conf) continue;
          const [id, cls] = bestClass(p, j + 5, n),
            score = obj * cls;
          if (score < conf) continue;
          const cx = (p[j] + x) * stride,
            cy = (p[j + 1] + y) * stride;
          const w = Math.exp(clip(p[j + 2], -16, 16)) * stride,
            h = Math.exp(clip(p[j + 3], -16, 16)) * stride;
          add([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], id, score);
        }
    }
  } else if (spec.architecture === "nanodet") {
    for (const level of spec.outputs) {
      const s = level.stride,
        k = Math.floor(spec.input_size / s),
        rows = k * k;
      const st = outputs[level.scores],
        bt = outputs[level.boxes];
      if (!st || !bt || st.dims.join(",") !== `1,${rows},${n}` || bt.dims.join(",") !== `1,${rows},32`) {
        throw new Error("Unexpected NanoDet tensor shape");
      }
      for (let i = 0; i < rows; i++) {
        const [id, score] = bestClass(st.data, i * n, n);
        if (score < conf) continue;
        const cx = (i % k) * s + (s - 1) / 2,
          cy = Math.floor(i / k) * s + (s - 1) / 2;
        const off = i * 32,
          d = [0, 1, 2, 3].map((q) => expectation(bt.data, off + q * 8) * s);
        add([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], id, score);
      }
    }
  } else throw new Error("Unsupported model architecture");
  return suppress(candidates, iou, maxDetections).map((det) => ({
    ...det,
    confidence: Math.round(det.confidence * 1e6) / 1e6,
    box: det.box.map((x) => Math.round(x * 1000) / 1000),
  }));
}

export function quantile(values, q) {
  if (!values.length) return null;
  const sorted = values.slice().sort((a, b) => a - b),
    i = (sorted.length - 1) * q;
  return sorted[Math.floor(i)] + (sorted[Math.ceil(i)] - sorted[Math.floor(i)]) * (i - Math.floor(i));
}
