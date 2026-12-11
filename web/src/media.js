// Validate dimensions before allocating decoded pixels. Only still JPEG/PNG/WebP.
export const MAX_IMAGE_BYTES = 12 * 1024 * 1024,
  MAX_PIXELS = 24000000,
  MAX_BATCH_BYTES = 48 * 1024 * 1024;
const ascii = (bytes, offset, length) => String.fromCharCode(...bytes.subarray(offset, offset + length));
const imageSize = (width, height, format) => {
  if (!width || !height || width * height > MAX_PIXELS || Math.max(width, height) > 16000)
    throw new Error("Image exceeds the 24 megapixel or dimension budget");
  return { width, height, format };
};
export function inspectImage(buffer) {
  const a = new Uint8Array(buffer),
    d = new DataView(buffer);
  if (a.length < 12 || a.length > MAX_IMAGE_BYTES) throw new Error("Invalid image size");
  if (d.getUint32(0) === 0x89504e47 && d.getUint32(4) === 0x0d0a1a0a) {
    if (a.length < 33 || ascii(a, 12, 4) !== "IHDR") throw new Error("Invalid PNG header");
    let cursor = 8;
    while (cursor + 12 <= a.length) {
      const size = d.getUint32(cursor),
        type = ascii(a, cursor + 4, 4);
      if (type === "acTL") throw new Error("Animated images are not supported");
      if (size > a.length - cursor - 12) throw new Error("Truncated PNG");
      cursor += size + 12;
    }
    return imageSize(d.getUint32(16), d.getUint32(20), "PNG");
  }
  if (a[0] === 0xff && a[1] === 0xd8) {
    let p = 2;
    while (p + 4 <= a.length) {
      if (a[p++] !== 0xff) break;
      while (p < a.length && a[p] === 0xff) p++;
      const marker = a[p++];
      if (marker === 0xd9 || marker === 0xda) break;
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
      if (p + 2 > a.length) break;
      const len = d.getUint16(p);
      if (len < 2 || p + len > a.length) break;
      if ([0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf].includes(marker)) {
        if (len < 8) break;
        return imageSize(d.getUint16(p + 5), d.getUint16(p + 3), "JPEG");
      }
      p += len;
    }
    throw new Error("Invalid JPEG header");
  }
  if (ascii(a, 0, 4) === "RIFF" && ascii(a, 8, 4) === "WEBP") {
    let p = 12,
      dimensions = null;
    while (p + 8 <= a.length) {
      const type = ascii(a, p, 4),
        n = d.getUint32(p + 4, true),
        s = p + 8;
      if (n > a.length - s) throw new Error("Truncated WebP");
      if (type === "ANIM" || type === "ANMF") throw new Error("Animated images are not supported");
      if (type === "VP8X" && n >= 10) {
        if (a[s] & 2) throw new Error("Animated images are not supported");
        const u24 = (i) => a[i] + (a[i + 1] << 8) + (a[i + 2] << 16);
        dimensions = imageSize(u24(s + 4) + 1, u24(s + 7) + 1, "WebP");
      } else if (type === "VP8 " && n >= 10 && !dimensions) {
        if (a[s + 3] !== 0x9d || a[s + 4] !== 1 || a[s + 5] !== 0x2a) throw new Error("Invalid WebP header");
        dimensions = imageSize(d.getUint16(s + 6, true) & 0x3fff, d.getUint16(s + 8, true) & 0x3fff, "WebP");
      } else if (type === "VP8L" && n >= 5 && !dimensions) {
        if (a[s] !== 0x2f) throw new Error("Invalid lossless WebP header");
        const bits = d.getUint32(s + 1, true);
        dimensions = imageSize((bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1, "WebP");
      }
      p = s + n + (n % 2);
    }
    if (dimensions) return dimensions;
    throw new Error("Invalid WebP header");
  }
  throw new Error("Only JPEG, PNG or WebP files are accepted");
}

export async function decodeStill(file) {
  if (!file || !file.size || file.size > MAX_IMAGE_BYTES) throw new Error("Image must be 1 byte–12 MiB");
  if (file.type && !["image/jpeg", "image/png", "image/webp", "application/octet-stream"].includes(file.type))
    throw new Error("Unsupported image media type");
  inspectImage(await file.arrayBuffer());
  let bitmap;
  if (typeof createImageBitmap === "function") {
    try {
      bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch {
      /* Safari fallback */
    }
  }
  if (!bitmap) {
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      bitmap = image;
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const width = bitmap.width || bitmap.naturalWidth,
    height = bitmap.height || bitmap.naturalHeight;
  if (!width || !height || width * height > MAX_PIXELS) {
    bitmap.close?.();
    throw new Error("Decoded dimensions exceed image budget");
  }
  return bitmap;
}
