// Camera estimation in the browser: COLMAP SIFT in Web Workers, SIFT matching
// on the GPU and COLMAP's geometric verification, view-graph calibration and
// global mapper in a worker.
import { exhaustivePairs } from "./pairs.js";
import { fromColmapModel, pointColor, readColmapBinary } from "./colmap-files.js";
import { SiftMatcher } from "./sift-matcher.js";
const buildWorkers = {
    "": () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" }),
    "64": () => new Worker(new URL("./worker64.js", import.meta.url), { type: "module" }),
    "-simd": () => new Worker(new URL("./worker-simd.js", import.meta.url), { type: "module" }),
    "-simd-mt": () => new Worker(new URL("./worker-simd-mt.js", import.meta.url), { type: "module" }),
    "64-simd-mt": () => new Worker(new URL("./worker64-simd-mt.js", import.meta.url), { type: "module" }),
    "-jspi": () => new Worker(new URL("./worker-jspi.js", import.meta.url), { type: "module" }),
    "64-jspi": () => new Worker(new URL("./worker64-jspi.js", import.meta.url), { type: "module" }),
};
/**
 * Whether the `-jspi` builds run here: they need JavaScript Promise Integration
 * (Chrome 137+), through which global positioning can wait on a GPU solver.
 */
export function supportsJSPI() {
    return typeof WebAssembly.Suspending === "function";
}
/**
 * Whether the threaded builds can run here: they share their memory between
 * workers, which browsers allow only on cross-origin isolated pages.
 */
export function supportsThreads() {
    return typeof SharedArrayBuffer !== "undefined" && globalThis.crossOriginIsolated === true;
}
/** Linear solvers for global positioning (COLMAP uses the first). */
export const positioningSolvers = ["sparse_schur", "iterative_schur", "cgnr", "sparse_normal_cholesky"];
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
                reject(new Error(m.text.startsWith("GLOMAP") ? m.text : `COLMAP: ${m.text}`));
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
    const gpu = options.sift === "gpu";
    const n = Math.max(1, Math.min(images.length, options.workers ?? (gpu ? 2 : defaultWorkers())));
    const workers = Array.from({ length: n }, gpu ? () => new Worker(new URL("./sift-gpu-worker.js", import.meta.url), { type: "module" }) : buildWorkers[options.variant ?? ""]);
    const results = new Array(images.length);
    let next = 0, done = 0;
    try {
        await Promise.all(workers.map(async (w) => {
            while (next < images.length) {
                const id = next++;
                const m = await request(w, { kind: "extract", id, data: imageData(images[id]), mask: masks?.[id] ?? undefined, alpha: options.alpha === "mask" ? "mask" : undefined }, undefined, signal);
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
function pairWorkerCount(n) {
    if (typeof n === "number")
        return Math.max(0, Math.floor(n));
    const cores = typeof navigator !== "undefined" && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    return Math.max(1, Math.min(12, cores - 2));
}
export async function reconstruct(names, features, matches, options = {}) {
    const { width, height } = features[0];
    if (features.some((f) => f.width !== width || f.height !== height))
        throw new Error("All images must have the same size (one shared camera).");
    const wide = options.memory64 === true || (options.memory64 === "auto" && supportsMemory64());
    if (wide && !supportsMemory64())
        throw new Error("This browser has no wasm64 (Memory64); use Chrome 133+ or Firefox 134+, or memory64: false.");
    const glomap = options.mapper === "glomap";
    const variant = options.variant ?? (glomap ? (wide ? "64-jspi" : "-jspi") : wide ? "64" : "");
    if (glomap && !variant.endsWith("-jspi"))
        throw new Error("GLOMAP maps with the -jspi builds (variant \"-jspi\" or \"64-jspi\").");
    const cameraModel = options.cameraModel ?? (glomap ? "simple_radial_per_image" : "simple_pinhole");
    if (variant.endsWith("-mt") && !supportsThreads())
        throw new Error("The threaded builds need a cross-origin isolated page (COOP and COEP headers).");
    if (variant.startsWith("64") && !supportsMemory64())
        throw new Error("This browser has no wasm64 (Memory64).");
    if (variant.endsWith("-jspi") && !supportsJSPI())
        throw new Error("The -jspi builds need JavaScript Promise Integration (Chrome 137+).");
    const w = buildWorkers[variant]();
    // Keys as native/entry/web.cc MapOption.
    const solver = options.positioningSolver ? positioningSolvers.indexOf(options.positioningSolver) + 1 : 0;
    const mapOptions = [
        options.maxTracks, options.tracksPerView, options.positioningIterations, options.bundleIterations,
        options.positioningOrdering ? 1 : 0, options.verbose ? 1 : 0, options.threads, solver,
        // With GLOMAP, COLMAP only verifies: positioning and bundle adjustment go to GLOMAP's worker.
        !glomap && options.externalPositioning ? 1 + ["gpu", "cpu", "check"].indexOf(options.centreSolve ?? "gpu") : 0,
        variant.endsWith("-jspi") ? pairWorkerCount(options.pairWorkers) : 0,
        !glomap && variant.endsWith("-jspi") && options.bundleAdjustment ? 1 + ["gpu", "cpu", "check"].indexOf(options.bundleAdjustment) : 0,
        ["simple_pinhole", "simple_radial_per_image", "simple_radial", "simple_pinhole_per_image"].indexOf(cameraModel),
        glomap ? 1 : 0,
    ].map((v) => v ?? 0);
    // Trailing zeros (defaults) are left out, so that builds with fewer options take the request.
    while (mapOptions.length && mapOptions[mapOptions.length - 1] === 0)
        mapOptions.pop();
    let r;
    try {
        r = await request(w, { kind: "map", width, height, names, keypoints: features.map((f) => f.keypoints), matches, seed: options.seed ?? 0, options: mapOptions }, options.onLog, options.signal);
    }
    finally {
        w.terminate();
    }
    if (glomap) {
        if (!r.database)
            throw new Error("COLMAP returned no database");
        const g = variant.startsWith("64")
            ? new Worker(new URL("./glomap64-worker.js", import.meta.url), { type: "module" })
            : new Worker(new URL("./glomap-worker.js", import.meta.url), { type: "module" });
        let files;
        try {
            files = await request(g, {
                kind: "glomap", database: r.database, verbose: options.verbose, relposeWorkers: pairWorkerCount(options.pairWorkers),
                positioning: options.externalPositioning ? 1 + ["gpu", "cpu", "check"].indexOf(options.centreSolve ?? "gpu") : 0,
                bundleAdjustment: options.bundleAdjustment ? 1 + ["gpu", "cpu", "check"].indexOf(options.bundleAdjustment) : 0,
            }, options.onLog, options.signal);
        }
        finally {
            g.terminate();
        }
        return fromColmapModel(readColmapBinary(files), names, features);
    }
    const radial = cameraModel === "simple_radial_per_image" || cameraModel === "simple_radial";
    const perImage = cameraModel === "simple_radial_per_image" || cameraModel === "simple_pinhole_per_image";
    const cameraOf = (i) => {
        const q = r.intrinsics.subarray(4 * i, 4 * i + 4);
        return { model: radial ? "SIMPLE_RADIAL" : "SIMPLE_PINHOLE", width, height, focal: q[0], cx: q[1], cy: q[2], ...(radial ? { k: q[3] } : {}) };
    };
    const images = names.map((name, i) => {
        const p = r.poses.subarray(13 * i, 13 * i + 13);
        return p[0]
            ? { name, registered: true, R: Float64Array.from(p.subarray(1, 10)), t: [p[10], p[11], p[12]], ...(perImage ? { camera: cameraOf(i) } : {}) }
            : { name, registered: false, R: null, t: null };
    });
    const points = [];
    for (let j = 0, at = 0; j < r.points.length / 4; j++) {
        const len = r.tracks[at++];
        const track = [];
        for (let k = 0; k < len; k++, at += 2)
            track.push([r.tracks[at], r.tracks[at + 1]]);
        points.push({ xyz: [r.points[4 * j], r.points[4 * j + 1], r.points[4 * j + 2]], color: pointColor(features, track), error: r.points[4 * j + 3], track });
    }
    const first = images.findIndex((im) => im.registered);
    const camera = first >= 0 ? cameraOf(first) : { model: radial ? "SIMPLE_RADIAL" : "SIMPLE_PINHOLE", width, height, focal: r.camera[0], cx: r.camera[1], cy: r.camera[2] };
    return { camera, images, points };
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
    const { mapper, seed, memory64, maxTracks, tracksPerView, positioningIterations, bundleIterations, variant, threads, positioningSolver, positioningOrdering, verbose, externalPositioning, centreSolve, pairWorkers, cameraModel, bundleAdjustment } = options;
    const reconstruction = await reconstruct(names, features, matches, {
        mapper, seed, memory64, maxTracks, tracksPerView, positioningIterations, bundleIterations,
        variant, threads, positioningSolver, positioningOrdering, verbose, externalPositioning, centreSolve, pairWorkers, cameraModel, bundleAdjustment, onLog: options.onLog, signal,
    });
    onProgress?.({ stage: "mapping", done: 1, total: 1 });
    return { reconstruction, features, matches, timings: { features: t1 - t0, matching: t2 - t1, mapping: performance.now() - t2 } };
}
//# sourceMappingURL=estimate.js.map