// Browser decoding for trainer/data/colmap.py load_colmap_image: the equivalent of
// cv2.imread(path, IMREAD_IGNORE_ORIENTATION | (IMREAD_UNCHANGED if load_alpha else IMREAD_COLOR)) followed by the
// cvtColor to RGB or RGBA. Pixels come out exactly as libjpeg-turbo / libpng give them when the browser decodes with
// colour management off and no premultiplication; EXIF orientation, which browsers apply, is undone.

/** Width and height read from a PNG IHDR or JPEG SOF header (PIL Image.open(...).size for the formats PERF-GS samples). */
export function imageSizeFromHeader(bytes) {
  const b = bytes;
  if (b.length >= 24 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    return [dv.getUint32(16), dv.getUint32(20)];
  }
  if (b.length >= 4 && b[0] === 0xff && b[1] === 0xd8) {
    let o = 2;
    while (o + 9 < b.length) {
      if (b[o] !== 0xff) { o++; continue; }
      const m = b[o + 1];
      if (m === 0xff) { o++; continue; }
      if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { o += 2; continue; }
      const len = (b[o + 2] << 8) | b[o + 3];
      if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return [(b[o + 7] << 8) | b[o + 8], (b[o + 5] << 8) | b[o + 6]];
      o += 2 + len;
    }
  }
  throw new Error('OSError: cannot identify image file');
}

function tiffOrientation(b, t) {
  const le = b[t] === 0x49;
  const u16 = (o) => le ? b[o] | (b[o + 1] << 8) : (b[o] << 8) | b[o + 1];
  const u32 = (o) => le ? (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0 : ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0;
  const ifd = t + u32(t + 4);
  if (ifd + 2 > b.length) return 1;
  const count = u16(ifd);
  for (let i = 0; i < count; i++) {
    const e = ifd + 2 + 12 * i;
    if (e + 12 > b.length) break;
    if (u16(e) === 0x0112) { const v = u16(e + 8); return v >= 1 && v <= 8 ? v : 1; }
  }
  return 1;
}

/** EXIF orientation tag (1 to 8) of a JPEG (APP1 Exif) or PNG (eXIf chunk); 1 when absent. */
export function exifOrientation(bytes) {
  const b = bytes;
  if (b[0] === 0xff && b[1] === 0xd8) {
    let o = 2;
    while (o + 4 < b.length && b[o] === 0xff) {
      const m = b[o + 1], len = (b[o + 2] << 8) | b[o + 3];
      if (m === 0xda) break;
      if (m === 0xe1 && b[o + 4] === 0x45 && b[o + 5] === 0x78 && b[o + 6] === 0x69 && b[o + 7] === 0x66) return tiffOrientation(b, o + 10);
      o += 2 + len;
    }
    return 1;
  }
  if (b[0] === 0x89 && b[1] === 0x50) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    let o = 8;
    while (o + 8 <= b.length) {
      const len = dv.getUint32(o), type = String.fromCharCode(b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
      if (type === 'eXIf') return tiffOrientation(b, o + 8);
      if (type === 'IDAT' || type === 'IEND') break;
      o += 12 + len;
    }
  }
  return 1;
}

/** Undo the EXIF orientation transform a browser applied: displayed (dw x dh) -> stored pixels (sw x sh). */
export function undoOrientation(data, dw, dh, cn, orientation) {
  if (orientation <= 1) return { width: dw, height: dh, data };
  const swap = orientation >= 5;
  const sw = swap ? dh : dw, sh = swap ? dw : dh;
  const out = new Uint8Array(sw * sh * cn);
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    let X, Y;
    switch (orientation) {
      case 2: X = sw - 1 - x; Y = y; break;
      case 3: X = sw - 1 - x; Y = sh - 1 - y; break;
      case 4: X = x; Y = sh - 1 - y; break;
      case 5: X = y; Y = x; break;
      case 6: X = sh - 1 - y; Y = x; break;
      case 7: X = sh - 1 - y; Y = sw - 1 - x; break;
      default: X = y; Y = sw - 1 - x; break; // 8
    }
    const s = (Y * dw + X) * cn, d = (y * sw + x) * cn;
    for (let c = 0; c < cn; c++) out[d + c] = data[s + c];
  }
  return { width: sw, height: sh, data: out };
}

/** Whether cv2.imread(IMREAD_UNCHANGED) returns four channels: PNG colour types 4 and 6, or RGB / palette with tRNS
 * (OpenCV PngDecoder::readHeader); WebP with alpha (VP8X flag or VP8L alpha hint). JPEG never. */
export function sourceHasAlpha(bytes) {
  const b = bytes;
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    const colourType = b[25];
    if (colourType === 4 || colourType === 6) return true;
    if (colourType !== 2 && colourType !== 3) return false;
    let o = 8;
    while (o + 8 <= b.length) {
      const len = dv.getUint32(o), type = String.fromCharCode(b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
      if (type === 'tRNS') return len > 0;
      if (type === 'IDAT' || type === 'IEND') return false;
      o += 12 + len;
    }
    return false;
  }
  if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45) {
    const chunk = String.fromCharCode(b[12], b[13], b[14], b[15]);
    if (chunk === 'VP8X') return (b[20] & 0x10) !== 0;
    if (chunk === 'VP8L') return ((b[24] >> 4) & 1) === 1;
  }
  return false;
}

async function readbackWebGPU(device, bitmap) {
  const w = bitmap.width, h = bitmap.height;
  const texture = device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: 0x01 | 0x02 | 0x10 }); // COPY_SRC | COPY_DST | RENDER_ATTACHMENT
  device.queue.copyExternalImageToTexture({ source: bitmap }, { texture, premultipliedAlpha: false }, [w, h]);
  const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * h, usage: 0x0008 | 0x0001 }); // COPY_DST | MAP_READ
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [w, h]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(1);
  const mapped = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + w * 4), y * w * 4);
  buffer.unmap(); buffer.destroy(); texture.destroy();
  return out;
}

function readbackCanvas(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  return new Uint8Array(ctx.getImageData(0, 0, bitmap.width, bitmap.height).data.buffer);
}

/** Decode image bytes as load_colmap_image sees them after cvtColor: {width, height, channels: 3 | 4, data: Uint8Array}.
 * With a GPUDevice the pixels are read back through WebGPU (no premultiplication, exact for any alpha); without one an
 * OffscreenCanvas is used, which premultiplies, so a file with an alpha channel is refused rather than decoded inexactly. */
// The device decodeImage takes for an image with an alpha channel when the caller passes none (in a worker, say).
let ownDevice = null;
const alphaDevice = () => ownDevice ??= (async () => {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter();
  if (!adapter) throw new Error('decodeImage: an image with an alpha channel is decoded exactly through WebGPU (a 2D canvas premultiplies alpha), and WebGPU is not available here');
  return adapter.requestDevice();
})();

export async function decodeImage(bytes, { loadAlpha = false, device = null } = {}) {
  if (!device && sourceHasAlpha(bytes)) device = await alphaDevice();
  const bitmap = await createImageBitmap(new Blob([bytes]), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const rgba = device ? await readbackWebGPU(device, bitmap) : readbackCanvas(bitmap);
  const shown = undoOrientation(rgba, bitmap.width, bitmap.height, 4, exifOrientation(bytes));
  bitmap.close();
  const channels = loadAlpha && sourceHasAlpha(bytes) ? 4 : 3;
  if (channels === 4) return { width: shown.width, height: shown.height, channels, data: shown.data };
  const n = shown.width * shown.height, data = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { data[3 * i] = shown.data[4 * i]; data[3 * i + 1] = shown.data[4 * i + 1]; data[3 * i + 2] = shown.data[4 * i + 2]; }
  return { width: shown.width, height: shown.height, channels, data };
}
