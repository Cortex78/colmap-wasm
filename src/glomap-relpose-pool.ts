// GLOMAP's relative pose estimation in a pool of workers (src/glomap-relpose-worker.ts), each with
// its own wasm32 GLOMAP. The GLOMAP worker's module hands over a descriptor (native/glomap/entry/
// web.cc, EstimateRelativePosesExternally): an image table (features, camera), a pair table
// (images, matches) and the results to fill. PoseLib's RANSAC is seeded per call, so each pair
// gets the pose GLOMAP's own thread pool would give it, in any order.

import type { GlomapModule } from "../wasm/glomap-jspi.mjs";

export const RELPOSE_CAMERA = 16, RELPOSE_IMAGE = 18, RELPOSE_PAIR = 4, RELPOSE_RESULT = 8;

/** To a relative-pose worker: the pair's cameras and matches; features travel once per job and worker. */
export interface RelposeRequest {
  id: number;
  job: number;
  cameras: Float64Array;
  img1: { key: number; xy?: Float64Array };
  img2: { key: number; xy?: Float64Array };
  /** n × 2, column-major (GLOMAP's Eigen::MatrixXi). */
  matches: Int32Array;
}

export interface RelposeReply {
  id: number;
  result?: Float64Array;
  error?: string;
}

class RelposeWorker {
  readonly worker: Worker;
  readonly sent = new Set<number>();
  job = -1;
  private next = 0;
  private pending = new Map<number, (r: RelposeReply) => void>();
  constructor() {
    this.worker = new Worker(new URL("./glomap-relpose-worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<RelposeReply>) => {
      const p = this.pending.get(ev.data.id);
      this.pending.delete(ev.data.id);
      p?.(ev.data);
    };
    this.worker.onerror = (ev) => {
      const error = `relative-pose worker: ${ev.message || "failed to load"}`;
      for (const p of this.pending.values()) p({ id: -1, error });
      this.pending.clear();
    };
  }
  run(request: Omit<RelposeRequest, "id">, transfer: Transferable[]): Promise<RelposeReply> {
    const id = this.next++;
    return new Promise((resolve) => {
      this.pending.set(id, resolve);
      this.worker.postMessage({ ...request, id }, transfer);
    });
  }
}

let pool: RelposeWorker[] = [];
let jobs = 0;

/** Starts the pool (no-op when it has this many workers), so that the workers load while GLOMAP reads the database. */
export function warmRelposePool(size: number) {
  while (pool.length < size) pool.push(new RelposeWorker());
}

/** Estimates the pairs at a descriptor address in the pool; false declines (GLOMAP then estimates them itself). */
export async function solveRelposeInWorkers(m: GlomapModule, descriptor: number, log: (line: string) => void): Promise<boolean> {
  const t0 = performance.now();
  const d = m.HEAPF64.slice(descriptor / 8, descriptor / 8 + 6);
  const n = d[0], nImages = d[1], size = Math.max(1, Math.round(d[5]));
  const images = m.HEAPF64.slice(d[2] / 8, d[2] / 8 + RELPOSE_IMAGE * nImages);
  const pairs = m.HEAPF64.slice(d[3] / 8, d[3] / 8 + RELPOSE_PAIR * n);
  const resultsAt = d[4];
  warmRelposePool(size);
  const workers = pool.slice(0, size);
  const job = jobs++;
  const features = new Map<number, Float64Array>();
  const xy = (i: number) => {
    let v = features.get(i);
    if (!v) {
      const at = images[RELPOSE_IMAGE * i], count = images[RELPOSE_IMAGE * i + 1];
      features.set(i, (v = m.HEAPF64.slice(at / 8, at / 8 + 2 * count)));
    }
    return v;
  };
  const camera = (i: number) => images.subarray(RELPOSE_IMAGE * i + 2, RELPOSE_IMAGE * (i + 1));
  let next = 0, failed: string | null = null, estimated = 0;
  const lane = async (w: RelposeWorker) => {
    if (w.job !== job) { w.job = job; w.sent.clear(); }
    while (failed === null) {
      const k = next++;
      if (k >= n) return;
      const [i1, i2, at, count] = pairs.subarray(RELPOSE_PAIR * k, RELPOSE_PAIR * (k + 1));
      const ref = (i: number) => {
        if (w.sent.has(i)) return { key: i };
        w.sent.add(i);
        return { key: i, xy: xy(i) };
      };
      const cameras = new Float64Array(2 * RELPOSE_CAMERA);
      cameras.set(camera(i1), 0);
      cameras.set(camera(i2), RELPOSE_CAMERA);
      const matches = m.HEAP32.slice(at / 4, at / 4 + 2 * count);
      const reply = await w.run({ job, cameras, img1: ref(i1), img2: ref(i2), matches }, [matches.buffer, cameras.buffer]);
      if (reply.error || !reply.result) { failed = reply.error ?? "no result"; return; }
      // The module's views can be replaced when its memory grows; take them fresh.
      m.HEAPF64.set(reply.result, resultsAt / 8 + RELPOSE_RESULT * k);
      estimated += reply.result[0] === 1 ? 1 : 0;
    }
  };
  await Promise.all(workers.flatMap((w) => [lane(w), lane(w)]));
  if (failed !== null) {
    log(`relative poses in workers failed (${failed}); GLOMAP estimates them itself`);
    return false;
  }
  log(`relative poses in ${workers.length} workers: ${estimated} of ${n} pairs, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return true;
}
