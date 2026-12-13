# colmap-wasm

**Unofficial** WebAssembly build of [COLMAP](https://github.com/colmap/colmap)
4.2.1 for the browser: COLMAP's own SIFT extraction, geometric verification,
view-graph calibration and global mapper (GLOMAP), plus exact SIFT matching on
WebGPU. Give it images, get cameras and a sparse point cloud, without a server.

**Live demo and write-up: [colmap.wasm.obraia.dev](https://colmap.wasm.obraia.dev)**
(drop a video or frames, see the cameras and points in 3D, download the
COLMAP model).

Not affiliated with or endorsed by the COLMAP authors. The goal is to offer
this upstream; until then, issues go here.

## What runs where

| Stage | Where | Same result as native COLMAP? |
| --- | --- | --- |
| SIFT extraction (`feature_extractor`, CPU defaults) | Web Workers, one wasm instance each | Keypoints to ~1e-5 px, identical descriptors |
| SIFT extraction with `sift: "gpu"` (`feature_extractor --FeatureExtraction.use_gpu 1`) | WebGPU compute shaders (SiftGPU's CUDA path in WGSL) | Every feature native SiftGPU writes, with the same descriptor; [docs/sift-gpu.md](docs/sift-gpu.md) |
| SIFT matching | WebGPU compute shader | Identical matches to `cpu_brute_force_matcher` |
| Geometric verification (`geometric_verifier`) | one worker | Identical with the same seed |
| View-graph calibration (`view_graph_calibrator`) | same worker | Seeded here; natively it runs unseeded |
| Global mapper (`global_mapper`) | same worker | Same intermediate counts; poses equal up to floating point |

Everything is seeded (default 0), so the same images give the same cameras.

On 90 images of 1024×1280 on an Apple M4 (Chrome): features 21 s (5 workers),
matching 4.7 s, mapping 45 s. The `.wasm` is 7 MB (2.1 MB gzipped).

## Install

```bash
npm install colmap-wasm
```

Requires a browser with WebGPU (for matching) and module Web Workers. No
`SharedArrayBuffer` or cross-origin isolation is needed.

With Vite, keep the package out of dependency pre-bundling so the worker and
`.wasm` URLs resolve:

```ts
// vite.config.ts
export default defineConfig({ optimizeDeps: { exclude: ["colmap-wasm"] } });
```

## Usage

```ts
import { estimatePoses, sequentialPairs, toColmapBinary } from "colmap-wasm";

const files: File[] = [...input.files!]; // same size; one shared SIMPLE_PINHOLE camera
const { reconstruction, features, timings } = await estimatePoses(files, {
  pairs: sequentialPairs(files.length, { window: 8, loop: true }), // default: all pairs
  onProgress: ({ stage, done, total }) => console.log(stage, done, total),
  onLog: (line) => console.log(line), // COLMAP's mapper log
});

for (const im of reconstruction.images) {
  if (im.registered) console.log(im.name, im.R, im.t); // world → camera, R row-major
}

// COLMAP sparse model (cameras.bin, images.bin, points3D.bin), e.g. for 3D Gaussian Splatting trainers
const sparse = toColmapBinary(reconstruction, features);
```

### API

- `estimatePoses(images, options)`: the whole pipeline. `images`: `File`s or
  `{ name, data: Blob }`. Options: `pairs`, `masks` (aligned with the images;
  0 = ignore, as COLMAP's `--ImageReader.mask_path`), `workers`, `seed`,
  `onProgress`, `onLog`, `signal`.
- `extractFeatures(images, options)`: COLMAP SIFT only (`Features`: keypoints
  `n×6`, descriptors `n×128`, colors `n×3`).
- `SiftMatcher.create({ device? })`, then
  `.match(descriptors, pairs, options)`: GPU matching with COLMAP's rule
  (`maxRatio` 0.8, `maxDistance` 0.7, `crossCheck`).
- `reconstruct(names, features, matches, options)`: verification,
  calibration and global mapper on your own features and matches.
- `exhaustivePairs(n)`, `sequentialPairs(n, { window, jumps, loop })`.
- `toColmapBinary(reconstruction, features)`: COLMAP binary model files.

All images share one `SIMPLE_PINHOLE` camera (focal estimated, principal
point at the centre), which suits video frames.

## Building from source

```bash
npm install
npm run build:wasm   # emsdk, Eigen, Ceres, glog, PoseLib, SQLite, COLMAP subset → wasm/ (~5 min clean)
npm run build        # TypeScript → dist/
npm test
npm run example      # examples/browser (pick images, download sparse/0)
npm run site:dev     # the demo site (site/), as on colmap.wasm.obraia.dev
```

The demo site is deployed to Cloudflare Workers static assets with
`npm run site:deploy` (`site/wrangler.jsonc`, custom domain
`colmap.wasm.obraia.dev`).

To check the build against a native COLMAP on your own images, stage by
stage, see [tools/compare](tools/compare/README.md).

`build:wasm` needs git, curl, Python ≥ 3.10 and the Boost headers
(`brew install boost` or `apt install libboost-dev`). Everything it downloads
is pinned (git commits, SHA-256 for archives) and goes to `.colmap/`.

### What is changed or left out

- [`native/patches/colmap-no-cholmod.patch`](native/patches/colmap-no-cholmod.patch):
  Eigen's `SimplicialLLT` instead of SuiteSparse's CHOLMOD (no SuiteSparse in
  the build; Ceres uses Eigen's sparse Cholesky too).
- [`native/patches/colmap-inline-thread-pool.patch`](native/patches/colmap-inline-thread-pool.patch):
  `ThreadPool` runs each task when it is added if emscripten has no pthreads.
- No OpenMP (a single-thread `omp.h`), no OpenImageIO (images are decoded by
  the browser; a minimal `Bitmap`), no faiss (matching is brute force on the
  GPU), no METIS, CUDA, GUI, MVS or ONNX features.
- [`native/entry/web.cc`](native/entry/web.cc) is the C API the worker calls;
  `main.cc` and `sift_main.cc` build Node tools (`colmap_gm.cjs`,
  `colmap_sift.cjs`) for comparisons with a native COLMAP (see
  [tools/compare](tools/compare/README.md)).

## License

BSD-3-Clause for this repository, like COLMAP. The compiled module includes
COLMAP, VLFeat, Ceres, Eigen, glog, PoseLib, SQLite and the Emscripten runtime:
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Built for [Gausify Orbit](https://github.com/obraia/gausify-orbit), an
in-browser orbit-video-to-Gaussian-Splatting app.

## wasm64 and mapper bounds (branch memory64)

`WASM64=1 npm run build:wasm` builds the same code for wasm64 (Memory64) as `wasm/colmap64.{mjs,wasm}`, which may use up to 16 GB where the wasm32 build stops at 4 GB. Chrome 133+ and Firefox 134+ run it; Safari does not. `reconstruct` and `estimatePoses` take:

- `memory64: true | "auto" | false`: map with the wasm64 build (`"auto"`: where `supportsMemory64()` is true). Default `false`.
- `maxTracks`: at most this many tracks, the longest first, enter global positioning and bundle adjustment (COLMAP `GlobalMapperOptions::keep_max_num_tracks`).
- `tracksPerView`: stop selecting tracks once every image has this many (`track_required_tracks_per_view`).
- `positioningIterations`, `bundleIterations`: solver iterations of global positioning and rounds of bundle adjustment.

## SIMD and threads

`SIMD=1` adds 128-bit SIMD (`-msimd128`, compiler vectorisation), `SIMD=2` (`-sse`) also lets Eigen take its SSE paths through emscripten's SSE4.2 headers (an empty `<mmintrin.h>`, since Eigen 3.4.0 includes it and emscripten has no MMX, and the intrinsics rather than x86 assembly for `pmin`/`pmax`; on the bench scene it verifies in 4.6 s against 5.4 s and positions no faster), and `THREADS=1` adds pthreads (a pool of 34 workers at most; mimalloc in wasm64, whose per-thread heaps would exhaust the 4 GB of wasm32), alone or with `WASM64=1`: `wasm/colmap{64}{-simd}{-mt}.{mjs,wasm}`. Threads share memory between workers, which browsers allow only on cross-origin isolated pages (COOP `same-origin` and COEP `require-corp` or `credentialless`); `supportsThreads()` says whether the page is one. `reconstruct` and `estimatePoses` take:

- `variant`: `""`, `"64"`, `"-simd"`, `"-simd-mt"` or `"64-simd-mt"`; overrides `memory64`.
- `threads`: threads for geometric verification (pairs in parallel, each seeded on its own, so the result does not depend on the count) and the mapper (rotation averaging, global positioning and bundle adjustment through Ceres). Default: the cores, up to 16 (the worker pool is sized for 16).
- `positioningSolver`: `"sparse_schur"` (COLMAP's), `"iterative_schur"`, `"cgnr"` or `"sparse_normal_cholesky"`.
- `positioningOrdering`: keep the positioner's custom Schur ordering, which COLMAP drops when a seed is set.
- `verbose`: Ceres full reports (time in residual and Jacobian evaluation against the linear solver) in the log.

`node test/wasm-smoke.mjs` checks every build present in `wasm-test/` (SIFT, mapping of a synthetic scene with and without a track cap, and a 5 GiB allocation in wasm64); with `BENCH=1` it also maps a larger scene (60 cameras on a ring, 60,000 points, 227,000 observations) for each thread count and positioning solver and prints Ceres' time split. The workflow `wasm-variants.yml` builds, checks and benchmarks each variant in its own job and publishes `dist/`, `wasm/` and the benchmark logs to the `build-variants` branch.

## Global positioning on WebGPU (JSPI builds)

`JSPI=1` (with or without `WASM64=1`) builds `wasm/colmap{64}-jspi.{mjs,wasm}` with native wasm exceptions and JavaScript Promise Integration (Chrome 137+; `supportsJSPI()`). With `externalPositioning: true`, COLMAP's global positioner records its problem, after its seeded random start, without building Ceres' version of it, and hands it to the worker (`src/positioning-worker.ts`), which solves it with `solvePositioningGpu` on a WebGPU device of the worker, else with `solvePositioningCpu`, and hands the solution back before COLMAP's filters, bundle adjustment and retriangulation (patch `colmap-positioning-options.patch`). A declined problem is added to Ceres in the same order and solved as before, with bit-identical poses.

Both solvers take the steps of Ceres 2.2's Levenberg-Marquardt with `SPARSE_SCHUR` (`docs/gpu-positioning.md`); the CPU solver in double precision reproduces Ceres' iterations (`test/wasm-smoke.mjs` prints both). The GPU solver assembles each step in WGSL (single precision) and solves the dense centre system on the GPU (`src/centre-solve-gpu.ts`): a blocked Cholesky factorisation in double-float (pairs of f32, checked exact on the device at start), then one step of iterative refinement with residuals in quad-float. Its solutions are accurate to a few 1e-15 against a double-double reference, against up to 9e-10 for an f64 Cholesky on Kitchen's systems. Each iteration is one submission and one readback; the pipelines compile while COLMAP verifies the matches. `centreSolve: "check"` also solves every system on the CPU and reports both errors.

| Scene, Chrome, one thread | Observations | Positioning stage, GPU | Before (CPU centre solve) | Ceres in the same wasm |
|---|---|---|---|---|
| Mip-NeRF 360 Garden, 185 photos | 1,063,665 | 5.8 s | 30.1 s | 642 s (iterative Schur) |
| Mip-NeRF 360 Kitchen, 279 photos | 2,494,534 | 11.8 s | 56.7 s | 912 to 1,002 s (sparse Schur) |
| Tanks and Temples Truck, 63 photos (published demo) | 55,487 | 1.5 s | 8.6 s | |

The poses and points are those of every earlier run of each scene (Garden 185 poses, rotation error median 0.045°, 147,563 points; Kitchen 279 of 279, rotation median 0.114°, max 0.20°, position median 0.157 %, max 0.40 %, 288,378 points).

## Bundle adjustment on WebGPU, and pairs in worker pools (JSPI builds)

`bundleAdjustment: "gpu"` hands every bundle adjustment of the global mapper (the fixed-rotation and joint stages, retriangulation's point refinements, the final adjustment) to the worker: patch `colmap-external-bundle-adjuster.patch` records the problem `DefaultBundleAdjuster` would build (observations, constant blocks, manifolds, the two-camera gauge) and takes the solution back, and `src/bundle-adjustment-gpu.ts` solves it in double-float on WebGPU with Ceres 2.2's Levenberg-Marquardt steps: residuals and Jacobians per observation, points eliminated, the reduced camera system (a block per frame, shared cameras last) assembled and factorised on the GPU, frames and cameras kept in f64 on the CPU (`docs/gpu-bundle-adjustment.md`). `solveBundleCpu` is the double-precision reference, and `solvePointsCpu` its bit-identical form for points-only problems (retriangulation's refinements), which the worker uses when the GPU fails on one; the smoke test solves each of the mapper's problems with it beside Ceres and matches Ceres' reported costs and iterations. Problems the GPU solver does not take (pose priors, rigs, other losses) go to Ceres unchanged.

`pairWorkers` (default `"auto"`: the cores less two, at most 12) runs the two-view estimations of geometric verification and of view-graph calibration's relative poses in a pool of workers, each with its own wasm32 instance (`cw_two_view`); each pair is seeded on its own, so the geometries are those of the mapping worker, and no SharedArrayBuffer is needed.

| Scene, Chrome, `-jspi` builds | Verification | View-graph calibration | Iterative bundle adjustment | Retriangulation | Mapper, all stages |
|---|---|---|---|---|---|
| Mip-NeRF 360 Garden, 185 photos, 1.06 M observations | 2.2 s (54 to 62 s before) | 2.9 s (85 to 100 s) | 9.7 s (98 s) | 47.9 s | 71.1 s (track establishment 7.1 s, was 43.4 s before the PairHash patch) |
| Mip-NeRF 360 Kitchen, 279 photos, 2.5 M observations | 13.6 s (356 to 435 s) | 2.7 s (100 s) | 17.9 s (333 to 383 s) | 131.5 s (465 to 530 s) | 216.7 s |

Poses and points are those of the Ceres runs: Garden 185 poses, rotation median 0.045° and max 0.08°, 147,563 points; Kitchen 279 poses, rotation 0.114° and 0.20°, position 0.158 % and 0.40 % of the camera spread, 288,379 points (one more than with Ceres). What remains of retriangulation is triangulation and track merging in wasm.

`cameraModel: "simple_radial_per_image"` gives each image its own SIMPLE_RADIAL camera, as `colmap feature_extractor` does without EXIF, and returns each image's camera (`images[i].camera`); `undistortCamera`, `undistortPoint` and `undistortImage` (`src/undistort.ts`) reproduce `colmap image_undistorter` for it (PINHOLE cameras without blank pixels, bilinear warp), and `toColmapBinary` writes per-image SIMPLE_RADIAL or PINHOLE cameras.

## GLOMAP 1.2.0 (JSPI builds)

`mapper: "glomap"` maps as PERF-GS does natively: COLMAP 4.2.1 verifies the matches and stops there (map option 12), its database goes to GLOMAP 1.2.0 (`glomap mapper`, built in `native/glomap` on the COLMAP commit and PoseLib it pins) in a worker of its own, without its `descriptors` and `pose_priors` tables, and the model comes back as COLMAP's binary files (`readColmapBinary`, `fromColmapModel`). Each image gets a SIMPLE_RADIAL camera, as `colmap feature_extractor` makes them. GLOMAP's relative poses run in a pool of workers (each pair as GLOMAP's own loop computes it, byte-identical models), and its global positioning and bundle adjustment go to the WebGPU solvers above through the same flat problem forms. Point colours follow `ExtractColorsForAllImages` (bilinear samples at the keypoints, averaged). On the database of a native PERF-GS run (Truck, every pair), GLOMAP in Chrome maps in 87 s where `glomap.exe` takes 430 s on the workstation's threads (retriangulation 32 s against 44 s), with 248 of 251 cameras within 0.23 % and 0.11° of it. A database with one shared camera gives a model with that one camera (`fromColmapModel` keeps it shared), as natively; PERF-GS fits its lens model only on such a model. See [docs/glomap.md](docs/glomap.md).

| Truck, 251 photos, Chrome | Verified pairs | Mapper | Poses against the published model | Points |
|---|---|---|---|---|
| GLOMAP, relative poses in 12 workers, positioning and BA (retriangulation's included) on WebGPU, best-matched partners, SIFT on WebGPU | 814 | 38.3 s (63.7 s from the photos) | 251 posed, rotation median 0.087°, max 0.17°; centres 0.107 % and 0.45 % of their spread | 56,245 |
| GLOMAP, Ceres, one thread, best-matched partners | 812 | 1,121 s | the same | 57,271 |
| COLMAP 4.2.1 global mapper, every pair | 31,375 | 85 s | 76 cameras turned by about 176° | 60,671 |

## SIFT on WebGPU (SiftGPU)

`extractFeatures(images, { sift: "gpu" })` extracts as `colmap feature_extractor` does with a GPU, PERF-GS's default on a CUDA machine: SiftGPU's CUDA path (as COLMAP 4.2.1 ships it, with the arguments COLMAP passes) ported to WGSL, in a worker (`src/sift-gpu.ts`, `src/sift-gpu-worker.ts`). Every stage follows the CUDA kernels: the upsampled first octave, the separable filters, the extremum and edge tests with SiftGPU's Newton step, the coarsest-first cap at 8,192, two orientations from smoothed 36-bin histograms, the 4 × 4 × 8 descriptor and COLMAP's L1-root conversion. On Truck's 251 photos it finds 98.2 % and 99.1 % of the features the two native GPU runs of the PERF-GS reference job wrote, each with the same descriptor to the byte, where those two runs share 88.5 %: native SiftGPU on that machine leaves 10 to 14 % of its features unwritten at the image origin, a different set each run, and this port has them. SIFT takes 10.5 s for the 251 photos (two workers) against 20.9 s on the CPU; GLOMAP then poses all 251 within 0.17° of the published model, 25.76 dB held out. See [docs/sift-gpu.md](docs/sift-gpu.md).
