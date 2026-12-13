// COLMAP (WebAssembly) in a Web Worker: SIFT extraction of one image at a
// time, or the mapping of a whole set (geometric verification, view-graph
// calibration, global mapper). One request at a time per worker. worker.ts
// serves the wasm32 build and worker64.ts the wasm64 (Memory64) build.

import type { ColmapModule } from "../wasm/colmap.mjs";
import type { FeaturesMessage, MapMessage, WorkerMessage, WorkerRequest } from "./protocol.ts";
import { finishFeatures, pixels, siftImage, type AlphaMode } from "./feature-image.ts";

const post = (m: WorkerMessage, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
const describe = (e: unknown) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e));

// Errors outside a request (or thrown asynchronously) would otherwise reach the
// page as an error event without a message.
self.addEventListener("error", (e) => {
  post({ kind: "error", text: describe(e.error ?? e.message) });
  e.preventDefault();
});
self.addEventListener("unhandledrejection", (e) => {
  post({ kind: "error", text: describe(e.reason) });
  e.preventDefault();
});

// Mapping logs are useful (stage timings, camera counts); extraction logs are noise.
let forwardLogs = false;

type CreateModule = typeof import("../wasm/colmap.mjs").default;

// Pointers come back as JS numbers from both builds (SIGNATURE_CONVERSIONS in
// native/entry/CMakeLists.txt); Number() keeps it so if a result arrives as a BigInt.
const at = (p: number | bigint) => Number(p);

function check(m: ColmapModule, r: number) {
  if (r < 0) throw new Error(m.UTF8ToString(m._cw_error()));
  return r;
}

async function extract(m: ColmapModule, data: Blob, maskData: Blob | undefined, id: number, alpha: AlphaMode = "ignore"): Promise<FeaturesMessage> {
  const full = await pixels(data, undefined, undefined, alpha);
  const img = await siftImage(data, full, alpha);
  const ptr = at(m._malloc(img.rgb.length));
  if (!ptr) throw new Error("out of memory");
  m.HEAPU8.set(img.rgb, ptr);
  let n: number;
  try {
    n = check(m, m._cw_extract(ptr, img.W, img.H));
  } finally {
    m._free(ptr);
  }
  const kp = m.HEAPF32.slice(at(m._cw_keypoints()) / 4, at(m._cw_keypoints()) / 4 + n * 6);
  const desc = m.HEAPU8.slice(at(m._cw_descriptors()), at(m._cw_descriptors()) + n * 128);
  return { kind: "features", id, ...(await finishFeatures(full, img, kp, desc, n, maskData)) };
}

async function map(m: ColmapModule, req: Extract<WorkerRequest, { kind: "map" }>): Promise<MapMessage> {
  forwardLogs = true;
  check(m, m._cw_map_begin(req.width, req.height));
  try {
    // Options before the images: the camera model (11) applies as they are added.
    (req.options ?? []).forEach((v, key) => check(m, m._cw_map_option(key, v)));
    req.names.forEach((name, i) => {
      const kp = req.keypoints[i];
      const namePtr = at(m.stringToNewUTF8(name));
      const kpPtr = at(m._malloc(Math.max(4, kp.byteLength)));
      if (!namePtr || !kpPtr) throw new Error("out of memory");
      m.HEAPF32.set(kp, kpPtr / 4);
      try {
        check(m, m._cw_map_image(namePtr, kpPtr, kp.length / 6));
      } finally {
        m._free(kpPtr);
        m._free(namePtr);
      }
    });
    for (const pm of req.matches) {
      const n = pm.ia.length;
      const ab = new Uint32Array(2 * n);
      for (let k = 0; k < n; k++) {
        ab[2 * k] = pm.ia[k];
        ab[2 * k + 1] = pm.ib[k];
      }
      const ptr = at(m._malloc(Math.max(4, ab.byteLength)));
      if (!ptr) throw new Error("out of memory");
      m.HEAPU32.set(ab, ptr / 4);
      try {
        check(m, m._cw_map_matches(pm.a, pm.b, ptr, n));
      } finally {
        m._free(ptr);
      }
    }
    positioningMode = req.options?.[8] ?? 0;
    bundleMode = req.options?.[10] ?? 0;
    if (bundleMode > 0) warmBundle?.();
    if (positioningMode > 0) warmPositioning?.();
    if ((req.options?.[9] ?? 0) > 0) warmPairs?.(req.options![9]);
    // A Promise in the JSPI builds, which can wait on an external positioning solver.
    const registered = check(m, await m._cw_map_run(req.seed));
    post({ kind: "log", text: `wasm memory: ${(m.HEAPU8.length / 2 ** 20).toFixed(0)} MB` });
    const nPts = m._cw_res_num_points();
    return {
      kind: "model",
      registered,
      camera: m.HEAPF64.slice(at(m._cw_res_camera()) / 8, at(m._cw_res_camera()) / 8 + 3),
      intrinsics: m.HEAPF64.slice(at(m._cw_res_intrinsics()) / 8, at(m._cw_res_intrinsics()) / 8 + 4 * req.names.length),
      poses: m.HEAPF64.slice(at(m._cw_res_poses()) / 8, at(m._cw_res_poses()) / 8 + 13 * req.names.length),
      points: m.HEAPF64.slice(at(m._cw_res_points()) / 8, at(m._cw_res_points()) / 8 + 4 * nPts),
      tracks: m.HEAP32.slice(at(m._cw_res_tracks()) / 4, at(m._cw_res_tracks()) / 4 + m._cw_res_tracks_size()),
      // Option 12 (verification only): the database as `colmap exhaustive_matcher` leaves it.
      ...((req.options?.[12] ?? 0) > 0
        ? { database: m.HEAPU8.slice(at(m._cw_map_db()), at(m._cw_map_db()) + Number(m._cw_map_db_size())) }
        : {}),
    };
  } finally {
    m._cw_map_end();
    forwardLogs = false;
  }
}

/**
 * Solves the positioning problem at a descriptor address (native/entry/web.cc); false declines.
 * `mode` is the request's external positioning option (1: centre systems on the GPU, 2: on the
 * CPU, 3: on the GPU, each also solved on the CPU and compared).
 */
export type PositioningSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void, mode: number) => Promise<boolean>;

let positioningMode = 0;
let bundleMode = 0;
let warmBundle: (() => void) | undefined;
let warmPositioning: (() => void) | undefined;
let warmPairs: ((workers: number) => void) | undefined;

/** Solves the bundle adjustment problem at a descriptor address (native/entry/web.cc); false declines. `mode` as option 10. */
export type BundleSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void, mode: number) => Promise<boolean>;

/** Estimates the two-view geometries of the pairs at a descriptor address (native/entry/web.cc); false declines. */
export type PairSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void) => Promise<boolean>;

/**
 * Serves requests on this worker with the given build of COLMAP; on the JSPI builds,
 * `positioningSolver` is offered global positioning when the request enables it, and `warm` is
 * called when such a request arrives (to prepare the solver while COLMAP verifies the matches).
 */
export function serve(
  createModule: CreateModule, positioningSolver?: PositioningSolver, warm?: () => void,
  pairs?: { solve: PairSolver; warm: (workers: number) => void },
  bundle?: { solve: BundleSolver; warm: () => void },
) {
  warmPositioning = warm;
  warmPairs = pairs?.warm;
  warmBundle = bundle?.warm;
  let instance: ColmapModule | null = null;
  const module: Promise<ColmapModule> = createModule({
    positioningSolver:
      positioningSolver &&
      (async (descriptor: number) =>
        instance ? positioningSolver(instance, descriptor, (text) => forwardLogs && post({ kind: "log", text }), positioningMode) : false),
    baSolver:
      bundle &&
      (async (descriptor: number) =>
        instance ? bundle.solve(instance, descriptor, (text) => forwardLogs && post({ kind: "log", text }), bundleMode) : false),
    pairSolver:
      pairs &&
      (async (descriptor: number) =>
        instance ? pairs.solve(instance, descriptor, (text) => forwardLogs && post({ kind: "log", text })) : false),
    print: (s) => forwardLogs && post({ kind: "log", text: s }),
    // glog lines: "I20261019 07:45:00.123 1 file.cc:123] text"
    printErr: (s) => forwardLogs && post({ kind: "log", text: s.replace(/^[IWEF]\d{8} [\d:.]+\s+\d+ [^\]]+\] /, "") }),
    // COLMAP CHECK failures and wasm traps end here (the call then throws).
    onAbort: (what) => post({ kind: "log", text: `COLMAP aborted: ${what}` }),
  });
  module.then((m) => (instance = m));
  self.onmessage = (ev: MessageEvent<WorkerRequest>) => handle(module, ev);
}

async function handle(module: Promise<ColmapModule>, ev: MessageEvent<WorkerRequest>) {
  try {
    const m = await module;
    const req = ev.data;
    if (req.kind === "extract") {
      const r = await extract(m, req.data, req.mask, req.id, req.alpha ?? "ignore");
      post(r, [r.keypoints.buffer, r.descriptors.buffer, r.colors.buffer, ...(r.colorSamples ? [r.colorSamples.buffer] : [])]);
    } else {
      const r = await map(m, req);
      post(r, [r.camera.buffer, r.intrinsics.buffer, r.poses.buffer, r.points.buffer, r.tracks.buffer, ...(r.database ? [r.database.buffer] : [])]);
    }
  } catch (e) {
    post({ kind: "error", text: describe(e) });
  }
}
