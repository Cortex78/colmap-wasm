// GLOMAP 1.2.0 (WebAssembly, native/glomap) in a Web Worker: `glomap mapper` on the database
// that COLMAP's verification left (map option 12), as PERF-GS runs it. glomap-worker.ts serves
// the wasm32 build and glomap64-worker.ts the wasm64 (Memory64) build; both are JSPI builds
// (wasm exceptions), where gl_run returns a Promise.

import type { GlomapModule } from "../wasm/glomap-jspi.mjs";
import type { GlomapMessage, GlomapRequest, WorkerMessage } from "./protocol.ts";
import { solveRelposeInWorkers, warmRelposePool } from "./glomap-relpose-pool.ts";

const post = (m: WorkerMessage, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
const describe = (e: unknown) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e));
self.addEventListener("error", (e) => {
  post({ kind: "error", text: describe(e.error ?? e.message) });
  e.preventDefault();
});
self.addEventListener("unhandledrejection", (e) => {
  post({ kind: "error", text: describe(e.reason) });
  e.preventDefault();
});

const at = (p: number | bigint) => Number(p);
type CreateModule = typeof import("../wasm/glomap-jspi.mjs").default;

async function run(m: GlomapModule, req: GlomapRequest): Promise<GlomapMessage> {
  m._gl_option(0, req.verbose ? 1 : 0);
  m._gl_option(1, req.relposeWorkers ?? 0);
  if ((req.relposeWorkers ?? 0) > 0) warmRelposePool(req.relposeWorkers!);
  const p = at(m._malloc(Math.max(4, req.database.byteLength)));
  if (!p) throw new Error("out of memory");
  m.HEAPU8.set(req.database, p);
  let registered: number;
  try {
    registered = await m._gl_run(p, req.database.byteLength);
  } finally {
    m._free(p);
  }
  if (registered < 0) throw new Error(`GLOMAP: ${m.UTF8ToString(at(m._gl_error()))}`);
  const file = (i: number) => m.HEAPU8.slice(at(m._gl_res_file(i)), at(m._gl_res_file(i)) + m._gl_res_file_size(i));
  post({ kind: "log", text: `wasm memory: ${(m.HEAPU8.length / 2 ** 20).toFixed(0)} MB` });
  const r: GlomapMessage = { kind: "glomap", registered, cameras: file(0), images: file(1), points3D: file(2) };
  m._gl_end();
  return r;
}

export function serveGlomap(createModule: CreateModule) {
  let instance: GlomapModule | null = null;
  const module = createModule({
    relposeSolver: async (descriptor: number) =>
      instance ? solveRelposeInWorkers(instance, descriptor, (text) => post({ kind: "log", text })) : false,
    print: (s) => post({ kind: "log", text: s }),
    // glog lines: "I20261019 07:45:00.123 1 file.cc:123] text"
    printErr: (s) => post({ kind: "log", text: s.replace(/^[IWEF]\d{8} [\d:.]+\s+\d+ [^\]]+\] /, "") }),
    onAbort: (what) => post({ kind: "log", text: `GLOMAP aborted: ${what}` }),
  });
  module.then((m) => (instance = m));
  self.onmessage = async (ev: MessageEvent<GlomapRequest>) => {
    try {
      const r = await run(await module, ev.data);
      post(r, [r.cameras.buffer, r.images.buffer, r.points3D.buffer]);
    } catch (e) {
      post({ kind: "error", text: describe(e) });
    }
  };
}
