// Camera estimation in the browser: COLMAP SIFT in Web Workers, SIFT matching
// on the GPU and COLMAP's geometric verification, view-graph calibration and
// global mapper in a worker.
import { exhaustivePairs } from "./pairs.js";
import { SiftMatcher } from "./sift-matcher.js";
const newWorker = () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const newWorker64 = () => new Worker(new URL("./worker64.js", import.meta.url), { type: "module" });
/**
 * Whether this browser runs wasm64 (Memory64): Chrome 133+ and Firefox 134+, not
 * Safari. Then `reconstruct` can use the wasm64 build, which may use up to 16 GB.
 */
export function supportsMemory64() {
    try {
        // A module with one memory whose limits flag (0x04) says 64-bit.
        return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 0]));
    }
    catch {
        return false;
    }
}
const aborted = () => new DOMException("cancelled", "AbortError");
/** One request on a worker; rejects on its errors and on `signal`. */
function request(w, req, log, signal) {
    return new Promise((resolve, reject) => {
        if (signal?.aborted)
            return reject(aborted());
        const abort = () => reject(aborted());
        signal?.addEventListener("abort", abort, { once: true });
        w.onmessage = (ev) => {
            const m = ev.data;
            if (m.kind === "log")
                return log?.(m.text);
            signal?.removeEventListener("abort", abort);
            if (m.kind === "error")
                reject(new Error(`COLMAP: ${m.text}`));
            else
                resolve(m);
        };
        // A worker the browser stops (often for lack of memory) gets no message.
        w.onerror = (e) => {
            e.preventDefault();
            const where = e.filename ? ` (${e.filename}:${e.lineno})` : "";
            reject(new Error(`COLMAP worker stopped: ${e.message || "no message from the browser; it may have run out of memory"}${where}`));
        };
        w.onmessageerror = () => reject(new Error("COLMAP worker: a message could not be read"));
        w.postMessage(req);
    });
}
const imageName = (im) => (im instanceof File ? im.name : im.name);
const imageData = (im) => (im instanceof File ? im : im.data);
/**
 * Default worker count: one per core but one, at most 6, and fewer on devices
 * with little memory (each SIFT worker holds a few hundred MB on large images).
 */
export function defaultWorkers() {
    const memGB = navigator.deviceMemory ?? 8;
    return Math.max(1, Math.min((navigator.hardwareConcurrency || 4) - 1, 6, Math.floor(memGB / 1.5)));
}
/** COLMAP SIFT (CPU defaults, as `colmap feature_extractor`) on every image. */
export async function extractFeatures(images, options = {}) {
    const { masks, onProgress, signal } = options;
    const n = Math.max(1, Math.min(images.length, options.workers ?? defaultWorkers()));
    const workers = Array.from({ length: n }, newWorker);
    const results = new Array(images.length);
    let next = 0, done = 0;
    try {
        await Promise.all(workers.map(async (w) => {
            while (next < images.length) {
                const id = next++;
                const m = await request(w, { kind: "extract", id, data: imageData(images[id]), mask: masks?.[id] ?? undefined }, undefined, signal);
                const { kind: _k, id: _i, ...features } = m;
                results[id] = features;
                onProgress?.(++done, images.length);
            }
        }));
    }
    finally {
        workers.forEach((w) => w.terminate());
    }
    return results;
}
/**
 * Geometric verification of the raw matches, view-graph calibration and the
 * global mapper (`colmap geometric_verifier` + `view_graph_calibrator` +
 * `global_mapper`). All images share one SIMPLE_PINHOLE camera, so they must
 * have the same size.
 */
export async function reconstruct(names, features, matches, options = {}) {
    const { width, height } = features[0];
    if (features.some((f) => f.width !== width || f.height !== height))
        throw new Error("All images must have the same size (one shared camera).");
    const wide = options.memory64 === true || (options.memory64 === "auto" && supportsMemory64());
    if (wide && !supportsMemory64())
        throw new Error("This browser has no wasm64 (Memory64); use Chrome 133+ or Firefox 134+, or memory64: false.");
    const w = wide ? newWorker64() : newWorker();
    // Keys as native/entry/web.cc MapOption.
    const mapOptions = [options.maxTracks, options.tracksPerView, options.positioningIterations, options.bundleIterations].map((v) => v ?? 0);
    let r;
    try {
        r = await request(w, { kind: "map", width, height, names, keypoints: features.map((f) => f.keypoints), matches, seed: options.seed ?? 0, options: mapOptions }, options.onLog, options.signal);
    }
    finally {
        w.terminate();
    }
    const images = names.map((name, i) => {
        const p = r.poses.subarray(13 * i, 13 * i + 13);
        return p[0]
            ? { name, registered: true, R: Float64Array.from(p.subarray(1, 10)), t: [p[10], p[11], p[12]] }
            : { name, registered: false, R: null, t: null };
    });
    const points = [];
    for (let j = 0, at = 0; j < r.points.length / 4; j++) {
        const len = r.tracks[at++];
        const track = [];
        for (let k = 0; k < len; k++, at += 2)
            track.push([r.tracks[at], r.tracks[at + 1]]);
        const [i0, k0] = track[0];
        const c = features[i0].colors.subarray(3 * k0, 3 * k0 + 3);
        points.push({ xyz: [r.points[4 * j], r.points[4 * j + 1], r.points[4 * j + 2]], color: [c[0], c[1], c[2]], error: r.points[4 * j + 3], track });
    }
    const [focal, cx, cy] = r.camera;
    return { camera: { model: "SIMPLE_PINHOLE", width, height, focal, cx, cy }, images, points };
}
/** Cameras and sparse points of a set of images, COLMAP-style, in the browser. */
export async function estimatePoses(images, options = {}) {
    const { onProgress, signal } = options;
    const names = images.map(imageName);
    const t0 = performance.now();
    const features = await extractFeatures(images, {
        masks: options.masks,
        workers: options.workers,
        signal,
        onProgress: (done, total) => onProgress?.({ stage: "features", done, total }),
    });
    const t1 = performance.now();
    const pairs = options.pairs ?? exhaustivePairs(images.length);
    const matcher = await SiftMatcher.create();
    let matches;
    try {
        matches = await matcher.match(features.map((f) => f.descriptors), pairs, { onProgress: (done, total) => onProgress?.({ stage: "matching", done, total }) });
    }
    finally {
        matcher.destroy();
    }
    if (signal?.aborted)
        throw aborted();
    const t2 = performance.now();
    onProgress?.({ stage: "mapping", done: 0, total: 1 });
    const { seed, memory64, maxTracks, tracksPerView, positioningIterations, bundleIterations } = options;
    const reconstruction = await reconstruct(names, features, matches, { seed, memory64, maxTracks, tracksPerView, positioningIterations, bundleIterations, onLog: options.onLog, signal });
    onProgress?.({ stage: "mapping", done: 1, total: 1 });
    return { reconstruction, features, matches, timings: { features: t1 - t0, matching: t2 - t1, mapping: performance.now() - t2 } };
}
//# sourceMappingURL=estimate.js.map