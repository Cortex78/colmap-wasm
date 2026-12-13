// colmap image_undistorter for one photo per message (see undistortScene in photos.js): decode, warp into the PINHOLE
// camera (bilinear, black outside), encode as COLMAP writes it (JPEG at quality 100, PNG kept PNG, RGB).
// image_undistorter reads a photo as RGB: a PNG with an alpha channel keeps its colour channels as stored and loses
// the alpha (decodeImage reads such a photo through WebGPU, where a 2D canvas would premultiply it).
// keepAlpha (alpha 'mask'): a photo with an alpha channel keeps it. The colours are multiplied by alpha before the
// bilinear warp (so that no colour stored under transparent pixels bleeds into the edges), divided by it after, and
// the photo is written as an RGBA PNG, exactly (a canvas would round the colours of nearly transparent pixels).
import { undistortImage } from '../../vendor/colmap-wasm/dist/index.js';
import { decodeImage, sourceHasAlpha } from '../data/decode.js';

const crcTable = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
const crc32 = (bytes) => { let c = 0xffffffff; for (let i = 0; i < bytes.length; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };

/** An 8-bit RGBA PNG of `rgba` (row filter None, zlib through CompressionStream). */
async function encodePngRgba(rgba, width, height) {
  const raw = new Uint8Array(height * (1 + 4 * width));
  for (let y = 0; y < height; y++) raw.set(rgba.subarray(4 * width * y, 4 * width * (y + 1)), y * (1 + 4 * width) + 1);
  const idat = new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
  const chunk = (type, data) => {
    const out = new Uint8Array(12 + data.length), dv = new DataView(out.buffer);
    dv.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
    return out;
  };
  const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width); dv.setUint32(4, height); ihdr[8] = 8; ihdr[9] = 6; // 8 bits, RGBA
  return new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', new Uint8Array(0))], { type: 'image/png' });
}

self.onmessage = async ({ data: { id, name, blob, cam, pin, keepAlpha = false } }) => {
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const alpha = keepAlpha && sourceHasAlpha(bytes);
    const img = await decodeImage(bytes, { loadAlpha: alpha });
    if (alpha && img.channels === 4) {
      const d = img.data;
      for (let i = 0; i < d.length; i += 4) { const a = d[i + 3]; for (let c = 0; c < 3; c++) d[i + c] = Math.round((d[i + c] * a) / 255); }
      const rgba = undistortImage({ data: d, width: img.width, height: img.height, channels: 4 }, cam, pin, { alpha: true });
      for (let i = 0; i < rgba.length; i += 4) { const a = rgba[i + 3]; for (let c = 0; c < 3; c++) rgba[i + c] = a ? Math.round((rgba[i + c] * 255) / a) : 0; }
      self.postMessage({ id, out: await encodePngRgba(rgba, pin.width, pin.height) });
      return;
    }
    const rgba = undistortImage({ data: img.data, width: img.width, height: img.height, channels: img.channels }, cam, pin);
    const canvas = new OffscreenCanvas(pin.width, pin.height);
    canvas.getContext('2d', { alpha: false }).putImageData(new ImageData(rgba, pin.width, pin.height), 0, 0);
    const out = await canvas.convertToBlob(/\.png$/i.test(name) ? { type: 'image/png' } : { type: 'image/jpeg', quality: 1 });
    self.postMessage({ id, out });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
