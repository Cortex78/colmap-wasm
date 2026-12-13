import { finishFeatures, pixels, siftImage } from "./feature-image.js";
import { greyFromRgba, SiftGpu } from "./sift-gpu.js";
const post = (m, transfer = []) => self.postMessage(m, transfer);
const describe = (e) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e));
let sift = null;
self.onmessage = async (ev) => {
    const req = ev.data;
    try {
        if (req.kind !== "extract")
            throw new Error("the SIFT GPU worker only extracts");
        sift ??= SiftGpu.create();
        const s = await sift;
        const full = await pixels(req.data, undefined, undefined, req.alpha ?? "ignore");
        const img = await siftImage(req.data, full, req.alpha ?? "ignore");
        const r = await s.extract(greyFromRgba(img.data, img.W, img.H), img.W, img.H);
        const out = await finishFeatures(full, img, r.keypoints, r.descriptors, r.count, req.mask);
        post({ kind: "features", id: req.id, ...out }, [out.keypoints.buffer, out.descriptors.buffer, out.colors.buffer, out.colorSamples.buffer]);
    }
    catch (e) {
        post({ kind: "error", text: describe(e) });
    }
};
//# sourceMappingURL=sift-gpu-worker.js.map