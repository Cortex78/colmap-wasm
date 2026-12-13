// colmap image_undistorter for one photo per message (see undistortScene in photos.js): decode, warp into the PINHOLE
// camera (bilinear, black outside), encode as COLMAP writes it (JPEG at quality 100, PNG kept PNG).
import { undistortImage } from '../../vendor/colmap-wasm/dist/index.js';
import { decodeImage } from '../data/decode.js';

self.onmessage = async ({ data: { id, name, blob, cam, pin } }) => {
  try {
    const img = await decodeImage(new Uint8Array(await blob.arrayBuffer()));
    const rgba = undistortImage({ data: img.data, width: img.width, height: img.height, channels: img.channels }, cam, pin);
    const canvas = new OffscreenCanvas(pin.width, pin.height);
    canvas.getContext('2d').putImageData(new ImageData(rgba, pin.width, pin.height), 0, 0);
    const out = await canvas.convertToBlob(/\.png$/i.test(name) ? { type: 'image/png' } : { type: 'image/jpeg', quality: 1 });
    self.postMessage({ id, out });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
