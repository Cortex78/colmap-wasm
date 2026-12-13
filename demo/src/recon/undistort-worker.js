// colmap image_undistorter for one photo per message (see undistortScene in photos.js): decode, warp into the PINHOLE
// camera (bilinear, black outside), encode as COLMAP writes it (JPEG at quality 100, PNG kept PNG, RGB).
// image_undistorter reads a photo as RGB: a PNG with an alpha channel keeps its colour channels as stored and loses
// the alpha. A 2D canvas would premultiply them by the alpha, so such a photo is decoded through WebGPU instead.
import { undistortImage } from '../../vendor/colmap-wasm/dist/index.js';
import { decodeImage, sourceHasAlpha } from '../data/decode.js';

let device = null;
const gpuDevice = () => device ??= (async () => {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('a photo has an alpha channel, and decoding it exactly needs WebGPU, which this worker does not have');
  return adapter.requestDevice();
})();

self.onmessage = async ({ data: { id, name, blob, cam, pin } }) => {
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const img = await decodeImage(bytes, sourceHasAlpha(bytes) ? { device: await gpuDevice() } : {});
    const rgba = undistortImage({ data: img.data, width: img.width, height: img.height, channels: img.channels }, cam, pin);
    const canvas = new OffscreenCanvas(pin.width, pin.height);
    canvas.getContext('2d', { alpha: false }).putImageData(new ImageData(rgba, pin.width, pin.height), 0, 0);
    const out = await canvas.convertToBlob(/\.png$/i.test(name) ? { type: 'image/png' } : { type: 'image/jpeg', quality: 1 });
    self.postMessage({ id, out });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
