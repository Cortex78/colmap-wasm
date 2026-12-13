// Module Web Worker of ./workers.js WorkerPool. Ops:
//   'target'  trainer/data/colmap.py load_colmap_image up to cv2.resize: {path, source, width, height, loadAlpha}
//             -> {width, height, channels, data: Uint8Array} (decodeImage: through an OffscreenCanvas, or through this
//             worker's own WebGPU device for a source with an alpha channel); premultiply: alpha_premultiply
//   'stereo'  trainer/data/stereo.py seed_from_stereo's triangulate(anchor) for one planned anchor:
//             {setup, plan, sources: [[path, Blob | ArrayBuffer | Uint8Array], ...]} -> triangulateAnchor's result
import { decodeImage } from './decode.js';
import { premultiplyU8, readBytes, resizeColmapImageU8 } from './colmap.js';
import { stereoImages, triangulateAnchor } from './stereo.js';

const OPS = {
  async target({ path, source, width, height, loadAlpha, premultiply = false }) {
    const decoded = await decodeImage(await readBytes(new Map([[path, source]]), path), { loadAlpha });
    const r = resizeColmapImageU8(premultiply ? premultiplyU8(decoded) : decoded, width, height);
    const data = r.data.byteOffset === 0 && r.data.byteLength === r.data.buffer.byteLength ? r.data : r.data.slice();
    return [{ ...r, data }, [data.buffer]];
  },
  async stereo({ setup, plan, sources }) {
    const r = await triangulateAnchor(setup, plan, stereoImages(setup, new Map(sources)));
    return [r, [r.world.buffer, r.rgb.buffer, r.footprint.buffer]];
  },
};

self.onmessage = async ({ data: { id, op, payload } }) => {
  try {
    const [result, transfer] = await OPS[op](payload);
    self.postMessage({ id, result }, transfer);
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};

// Every import above has loaded: the pool may send jobs.
self.postMessage({ ready: true });
