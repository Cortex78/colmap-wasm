// SiftGPU on WebGPU in a Web Worker (src/sift-gpu.ts): one image at a time, decoded and reduced as
// for COLMAP's CPU SIFT (feature-image.ts), grey as COLMAP's Bitmap::CloneAsGrey makes it.
import type { WorkerMessage, WorkerRequest } from "./protocol.ts";
import { finishFeatures, pixels, siftImage } from "./feature-image.ts";
import { greyFromRgba, SiftGpu } from "./sift-gpu.ts";

const post = (m: WorkerMessage, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
const describe = (e: unknown) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e));

let sift: Promise<SiftGpu> | null = null;

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  try {
    if (req.kind !== "extract") throw new Error("the SIFT GPU worker only extracts");
    sift ??= SiftGpu.create();
    const s = await sift;
    const full = await pixels(req.data, undefined, undefined, req.alpha ?? "ignore");
    const img = await siftImage(req.data, full, req.alpha ?? "ignore");
    const r = await s.extract(greyFromRgba(img.data, img.W, img.H), img.W, img.H);
    const out = await finishFeatures(full, img, r.keypoints, r.descriptors, r.count, req.mask);
    post({ kind: "features", id: req.id, ...out }, [out.keypoints.buffer, out.descriptors.buffer, out.colors.buffer, out.colorSamples.buffer]);
  } catch (e) {
    post({ kind: "error", text: describe(e) });
  }
};
