// Pairwise two-view estimation in a pool of workers (src/pair-worker.ts), each with its own
// instance of the plain wasm32 build. The mapping worker's COLMAP (JSPI builds) hands over a
// descriptor of tasks (native/entry/web.cc, EstimatePairsExternally) for geometric verification
// and for the relative poses of view-graph calibration; this reads the tasks out of its memory,
// spreads them over the pool and writes each result back. Every pair's RANSAC is seeded on its
// own, so the results are those the mapping worker would compute itself, in any order.

import type { Heap } from "./positioning.ts";

/** Packed sizes in doubles (native/entry/web.cc: kTwoViewOptionValues, kCameraValues, kTwoViewResultValues). */
export const TWO_VIEW_OPTIONS = 24, TWO_VIEW_CAMERA = 24, TWO_VIEW_RESULT = 96;

/** A message to a pair worker. Keypoints travel once per worker and job, keyed by their address. */
export interface PairRequest {
  id: number;
  job: number;
  calibrated: boolean;
  options: Float64Array;
  cameras: Float64Array;
  img1: { key: number; xy?: Float32Array | Float64Array };
  img2: { key: number; xy?: Float32Array | Float64Array };
  matches: Uint32Array;
}

export interface PairReply {
  id: number;
  result?: Float64Array;
  inliers?: Uint32Array;
  error?: string;
}

type Pending = { resolve: (r: PairReply) => void };

class PairWorker {
  readonly worker: Worker;
  readonly sent = new Set<number>();
  job = -1;
  private next = 0;
  private pending = new Map<number, Pending>();
  constructor() {
    this.worker = new Worker(new URL("./pair-worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<PairReply>) => {
      const p = this.pending.get(ev.data.id);
      this.pending.delete(ev.data.id);
      p?.resolve(ev.data);
    };
    this.worker.onerror = (ev) => {
      const error = `pair worker: ${ev.message || "failed to load"}`;
      for (const p of this.pending.values()) p.resolve({ id: -1, error });
      this.pending.clear();
    };
  }
  run(request: Omit<PairRequest, "id">, transfer: Transferable[]): Promise<PairReply> {
    const id = this.next++;
    return new Promise((resolve) => {
      this.pending.set(id, { resolve });
      this.worker.postMessage({ ...request, id }, transfer);
    });
  }
}

let pool: PairWorker[] = [];
let jobs = 0;

/** Starts the pool (no-op when it has this many workers), so that the workers load while COLMAP prepares. */
export function warmPairPool(size: number) {
  while (pool.length < size) pool.push(new PairWorker());
}

/** f32 copy when every value is an f32 (keypoints always are), else f64. */
function compact(xy: Float64Array): Float32Array | Float64Array {
  const f = Float32Array.from(xy);
  for (let i = 0; i < xy.length; i++) if (f[i] !== xy[i]) return xy;
  return f;
}

/**
 * Estimates the tasks at a descriptor address (native/entry/web.cc) in the pool and writes the
 * results into the module's memory; false declines (COLMAP then estimates the pairs itself).
 */
export async function solvePairsInWorker(m: Heap, descriptor: number, log: (line: string) => void): Promise<boolean> {
  const t0 = performance.now();
  const d = m.HEAPF64.slice(descriptor / 8, descriptor / 8 + 6);
  const calibrated = d[0] !== 0, n = d[1], size = Math.max(1, Math.round(d[5]));
  const options = m.HEAPF64.slice(d[2] / 8, d[2] / 8 + TWO_VIEW_OPTIONS);
  const cameras = m.HEAPF64.slice(d[3] / 8, d[3] / 8 + 2 * TWO_VIEW_CAMERA * n);
  const records = m.HEAPF64.slice(d[4] / 8, d[4] / 8 + 8 * n);
  warmPairPool(size);
  const workers = pool.slice(0, size);
  const job = jobs++;
  // Keypoints by address, read once per job (addresses are only valid within it).
  const images = new Map<number, Float32Array | Float64Array>();
  const xy = (addr: number, count: number) => {
    let v = images.get(addr);
    if (!v) images.set(addr, (v = compact(m.HEAPF64.slice(addr / 8, addr / 8 + 2 * count))));
    return v;
  };
  let nextTask = 0, failed: string | null = null, inliers = 0;
  const lane = async (w: PairWorker) => {
    if (w.job !== job) { w.job = job; w.sent.clear(); }
    while (failed === null) {
      const k = nextTask++;
      if (k >= n) return;
      const r = records.subarray(8 * k, 8 * k + 8);
      const ref = (addr: number, count: number) => {
        if (w.sent.has(addr)) return { key: addr };
        w.sent.add(addr);
        return { key: addr, xy: xy(addr, count) };
      };
      const img1 = ref(r[0], r[1]), img2 = ref(r[2], r[3]);
      const matches = m.HEAPU32.slice(r[4] / 4, r[4] / 4 + 2 * r[5]);
      const reply = await w.run(
        { job, calibrated, options, cameras: cameras.slice(2 * TWO_VIEW_CAMERA * k, 2 * TWO_VIEW_CAMERA * (k + 1)), img1, img2, matches },
        [matches.buffer],
      );
      if (reply.error || !reply.result || !reply.inliers) { failed = reply.error ?? "no result"; return; }
      // The module's views can be replaced when its memory grows; take them fresh.
      m.HEAPF64.set(reply.result, r[6] / 8);
      m.HEAPU32.set(reply.inliers, r[7] / 4);
      inliers += reply.result[1];
    }
  };
  // Two tasks in flight per worker hide the message round trips.
  await Promise.all(workers.flatMap((w) => [lane(w), lane(w)]));
  if (failed !== null) {
    log(`two-view estimation in workers failed (${failed}); COLMAP estimates the pairs itself`);
    return false;
  }
  log(`two-view estimation (${calibrated ? "calibrated" : "verification"}) in ${workers.length} workers: ${n} pairs, ` +
    `${inliers} inlier matches, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return true;
}
