#!/usr/bin/env node
// Builds COLMAP 4.2.1 (SIFT extraction, geometric verification, view-graph
// calibration, global mapper) as WebAssembly for src/worker.ts.
//
//   npm run build:wasm
//
// - Sources, toolchain and patches: native/ (fetch.sh, build.sh, entry/, patches/).
// - Work directory: .colmap/ (emsdk, sources, build; COLMAP_WASM_DIR overrides).
// - Output: wasm/colmap.{mjs,wasm} and its types (ES module for a Web Worker).
// - Requires git, curl, Python >= 3.10 (PYTHON overrides) and Boost headers
//   (BOOST_INC overrides; Homebrew `boost` or Debian `libboost-dev`).

import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const here = join(root, "native");
const work = process.env.COLMAP_WASM_DIR || join(root, ".colmap");
const out = join(root, "wasm");

function run(cmd, args, opts = {}) {
  console.log(`$ ${cmd} ${args.join(" ")}`);
  const r = spawnSync(cmd, args, { stdio: "inherit", ...opts });
  if (r.error) throw r.error;
  if (r.status !== 0) process.exit(r.status ?? 1);
}

/** First Python >= 3.10 found (emsdk needs it). */
function python() {
  if (process.env.PYTHON) return process.env.PYTHON;
  for (const p of ["python3.13", "python3.12", "python3.11", "python3.10", "/opt/homebrew/bin/python3", "python3"]) {
    const r = spawnSync(p, ["-c", "import sys; print(sys.version_info >= (3, 10))"], { encoding: "utf8" });
    if (r.status === 0 && r.stdout.trim() === "True") return p;
  }
  throw new Error("Python >= 3.10 not found (set PYTHON).");
}

function boost() {
  if (process.env.BOOST_INC) return process.env.BOOST_INC;
  const dir = ["/opt/homebrew/include", "/usr/local/include", "/usr/include"].find((d) => existsSync(join(d, "boost", "version.hpp")));
  if (!dir) throw new Error("Boost headers not found (brew install boost / apt install libboost-dev, or set BOOST_INC).");
  return dir;
}

mkdirSync(work, { recursive: true });
const env = { ...process.env, COLMAP_WASM_DIR: work, PYTHON: python(), BOOST_INC: boost() };
run("bash", [join(here, "fetch.sh")], { env });
run("bash", [join(here, "build.sh")], { env });
mkdirSync(out, { recursive: true });
// Variants: WASM64=1 (Memory64), SIMD=1 or 2, THREADS=1, named as native/build.sh tags its
// build tree: colmap{64}{-simd|-sse}{-mt}.{mjs,wasm}.
const flag = (k) => process.env[k] === "1";
const simd = { 1: "-simd", 2: "-sse" }[process.env.SIMD] ?? "";
const tag = (flag("WASM64") ? "64" : "") + simd + (flag("THREADS") ? "-mt" : "") + (flag("JSPI") ? "-jspi" : "");
const built = join(work, `build${tag}`, "colmap");
const name = `colmap${tag}`;
// The glue loads its .wasm (and, with threads, starts its workers from itself) by name.
const rename = (file, from, to) => writeFileSync(file, readFileSync(file, "utf8").replaceAll(from, to));
copyFileSync(join(built, "colmap.mjs"), join(out, `${name}.mjs`));
copyFileSync(join(built, "colmap.wasm"), join(out, `${name}.wasm`));
if (tag) {
  rename(join(out, `${name}.mjs`), "colmap.wasm", `${name}.wasm`);
  rename(join(out, `${name}.mjs`), "colmap.mjs", `${name}.mjs`);
}
// Node build of the same module, for test/wasm-smoke.mjs.
mkdirSync(join(root, "wasm-test"), { recursive: true });
copyFileSync(join(built, "colmap-node.mjs"), join(root, "wasm-test", `${name}-node.mjs`));
copyFileSync(join(built, "colmap-node.wasm"), join(root, "wasm-test", `${name}-node.wasm`));
rename(join(root, "wasm-test", `${name}-node.mjs`), "colmap-node.wasm", `${name}-node.wasm`);
rename(join(root, "wasm-test", `${name}-node.mjs`), "colmap-node.mjs", `${name}-node.mjs`);
// GLOMAP=1: also GLOMAP 1.2.0 on its own COLMAP (native/glomap), as glomap{tag}.{mjs,wasm} and
// a Node build in wasm-test/.
if (flag("GLOMAP")) {
  run("bash", [join(here, "glomap", "build.sh")], { env });
  const gbuilt = join(work, `build${tag}`, "glomap"), gname = `glomap${tag}`;
  copyFileSync(join(gbuilt, "glomap.mjs"), join(out, `${gname}.mjs`));
  copyFileSync(join(gbuilt, "glomap.wasm"), join(out, `${gname}.wasm`));
  if (tag) {
    rename(join(out, `${gname}.mjs`), "glomap.wasm", `${gname}.wasm`);
    rename(join(out, `${gname}.mjs`), "glomap.mjs", `${gname}.mjs`);
  }
  copyFileSync(join(gbuilt, "glomap-node.mjs"), join(root, "wasm-test", `${gname}-node.mjs`));
  copyFileSync(join(gbuilt, "glomap-node.wasm"), join(root, "wasm-test", `${gname}-node.wasm`));
  rename(join(root, "wasm-test", `${gname}-node.mjs`), "glomap-node.wasm", `${gname}-node.wasm`);
  writeFileSync(join(out, `${gname}.d.mts`), `export interface GlomapModule {
  HEAPU8: Uint8Array;
  HEAPF64: Float64Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  _gl_error(): number;
  /** Option for the next run: 0 verbose, 1 relative-pose workers (relposeSolver), 2 positioningSolver, 3 baSolver. */
  _gl_option(key: number, value: number): number;
  /** \`glomap mapper\` on an SQLite database's bytes; the number of registered images, -1 on error (a Promise in JSPI builds). */
  _gl_run(db: number, size: number): number | Promise<number>;
  /** The model's files: 0 cameras.bin, 1 images.bin, 2 points3D.bin. */
  _gl_res_file(which: number): number;
  _gl_res_file_size(which: number): number;
  _gl_end(): void;
  /** One pair's relative pose (for the workers of relposeSolver); 0 if estimated. */
  _gl_relpose(cameras: number, points1: number, points2: number, n: number, out: number): number;
  /** Sizes in doubles: 0 a packed camera, 1 an image table entry, 2 a pair table entry, 3 a result. */
  _gl_relpose_sizes(which: number): number;
  UTF8ToString(ptr: number): string;
}
export default function createModule(options?: {
  print?: (s: string) => void;
  printErr?: (s: string) => void;
  onAbort?: (what: unknown) => void;
  locateFile?: (path: string, prefix: string) => string;
  /** Estimates the relative poses at a descriptor address elsewhere (JSPI builds, option 1); false declines. */
  relposeSolver?: (descriptor: number) => Promise<boolean>;
  /** Global positioning at a descriptor address outside Ceres (JSPI builds, option 2); false declines. */
  positioningSolver?: (descriptor: number) => Promise<boolean>;
  /** Bundle adjustment at a descriptor address outside Ceres (JSPI builds, option 3); false declines. */
  baSolver?: (descriptor: number) => Promise<boolean>;
}): Promise<GlomapModule>;
`);
  console.log(`GLOMAP ${gname} → ${out}`);
}
// Types for the Emscripten module (native/entry/web.cc's C API), the same for every variant.
for (const types of new Set(["colmap.d.mts", "colmap64.d.mts", `${name}.d.mts`])) writeFileSync(
  join(out, types),
  `export interface ColmapModule {
  HEAPU8: Uint8Array;
  HEAPF32: Float32Array;
  HEAPF64: Float64Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  _cw_error(): number;
  _cw_extract(rgb: number, width: number, height: number): number;
  _cw_keypoints(): number;
  _cw_descriptors(): number;
  _cw_map_begin(width: number, height: number): number;
  _cw_map_option(key: number, value: number): number;
  _cw_map_image(name: number, keypoints: number, n: number): number;
  _cw_map_matches(a: number, b: number, matches: number, n: number): number;
  /** A Promise in the JSPI builds. */
  _cw_map_run(seed: number): number | Promise<number>;
  _cw_res_camera(): number;
  /** Per input index: focal length, principal point, radial distortion (4 doubles). */
  _cw_res_intrinsics(): number;
  /** After a run with map option 12 (verification only): the database's SQLite bytes and their size. */
  _cw_map_db(): number;
  _cw_map_db_size(): number;
  _cw_res_poses(): number;
  _cw_res_num_points(): number;
  _cw_res_points(): number;
  _cw_res_tracks_size(): number;
  _cw_res_tracks(): number;
  _cw_map_end(): void;
  /** Two-view geometry of one pair from packed options, cameras, keypoints and matches (native/entry/web.cc). */
  _cw_two_view(calibrated: number, options: number, cameras: number, points1: number, n1: number, points2: number, n2: number, matches: number, numMatches: number, result: number, inliers: number): number;
  /** Packed sizes: 0 options, 1 camera, 2 result (doubles). */
  _cw_two_view_sizes(which: number): number;
  UTF8ToString(ptr: number): string;
  stringToNewUTF8(s: string): number;
}
export default function createModule(options?: {
  print?: (s: string) => void;
  printErr?: (s: string) => void;
  onAbort?: (what: unknown) => void;
  locateFile?: (path: string, prefix: string) => string;
  /** JSPI builds: solves the positioning problem at a descriptor address (native/entry/web.cc). */
  positioningSolver?: (descriptor: number) => Promise<boolean>;
  /** JSPI builds: estimates the two-view geometries of the pairs at a descriptor address (native/entry/web.cc). */
  pairSolver?: (descriptor: number) => Promise<boolean>;
  /** JSPI builds: solves the bundle adjustment problem at a descriptor address (native/entry/web.cc). */
  baSolver?: (descriptor: number) => Promise<boolean>;
  /** Any build: solves the bundle adjustment problem at a descriptor address before returning. */
  baSolverSync?: (descriptor: number) => boolean;
  /** The module's wasm bytes, in place of fetching them. */
  wasmBinary?: ArrayBuffer | Uint8Array;
}): Promise<ColmapModule>;
`,
);
console.log(`COLMAP ${name} → ${out}`);
