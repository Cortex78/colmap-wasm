# GLOMAP 1.2.0 in the browser

`mapper: "glomap"` maps as PERF-GS's front end does natively (`src/trainer/frontend/reconstruction/pipeline.py`):

1. `colmap feature_extractor`: COLMAP SIFT, a SIMPLE_RADIAL camera per image, focal 1.2 × the larger side, no prior.
2. `colmap exhaustive_matcher`: the pairs matched (here on WebGPU) and verified (COLMAP 4.2.1's two-view estimation, in the pair workers of the JSPI builds).
3. A copy of the database without its `descriptors` and `pose_priors` tables, whose COLMAP 4 schemas GLOMAP's COLMAP cannot read.
4. `glomap mapper --database_path … --image_path … --output_path sparse`: GLOMAP 1.2.0 (0edb1b8) on the COLMAP commit its build pins (c5f9cef, 3.13.0.dev0) and PoseLib 2.0.5 (7e9f5f5), default options.
5. `colmap image_undistorter --output_type COLMAP` on `sparse/0` (`src/undistort.ts`).

## How it is built

`native/glomap` builds the mapper alone, in the JSPI jobs (`GLOMAP=1`), against the variant's prefix (Eigen 3.4, glog 0.7.1, Ceres 2.2 with Eigen's sparse Cholesky, SQLite 3.46), as `glomap-jspi` and `glomap64-jspi` (wasm exceptions, JSPI):

| File | Role |
| --- | --- |
| `build.sh` | Checks out the three pinned commits, applies `patches/colmap` and `patches/glomap`, builds the browser module and a Node build for the smoke test |
| `entry/CMakeLists.txt` | PoseLib 2.0.5 from source (its own umbrella header), COLMAP's util, math, geometry, sensor, scene, optim, estimators, sfm and the incremental pipeline's options, GLOMAP without its executables |
| `entry/web.cc` | `gl_run(db, size)`: the database bytes into MEMFS, the two tables dropped, `glomap mapper`, the `sparse/0` files back; the hand-overs below (options 1 to 3) and `gl_relpose` for the relative-pose workers |
| `entry/mapper.h`, `entry/run.cc` | `global_mapper.cc`'s mapper command on default options (`ONLY_POINTS` positioning), and the native reference `glomap_run` (`GLOMAP_DUMP_BA=dir` writes every bundle adjustment problem for comparisons) |
| `entry/stubs.cc` | The FreeImage `Bitmap` calls of point colour extraction (never reached: colours are computed in JavaScript) |
| `patches/glomap/glomap-no-cholmod.patch` | Eigen's `SimplicialLLT` for the L1 solver and rotation averaging, without SuiteSparse |
| `patches/glomap/glomap-single-thread.patch` | One Ceres thread when WebAssembly has no threads (natively: the cores) |
| `patches/glomap/glomap-external-relpose.patch` | `EstimateRelativePose`, the per-pair body of `EstimateRelativePoses`, and an external estimator for every pair |
| `patches/glomap/glomap-external-positioning.patch` | The ONLY_POINTS positioning problem recorded in the flat form of COLMAP 4.2.1's hook (trivial frames; Ceres builds it from the record if the solver declines) |
| `patches/glomap/glomap-external-bundle-adjuster.patch` | GLOMAP's bundle adjustment as `BundleAdjustmentProblem` (trivial frames, the first frame held, principal points fixed); a partial solution (termination 3) is kept and Ceres finishes from it |
| `patches/colmap/colmap-inline-thread-pool.patch` | COLMAP's `ThreadPool` runs tasks inline and `GetEffectiveNumThreads` is 1 without threads |
| `patches/colmap/colmap-external-points-bundle-adjuster.patch` | Retriangulation's points-only adjustments (poses and cameras held) to a process-wide external solver |

COLMAP 4.2.1's verification stops at map option 12 (`kVerifyOnly`) and hands its database over through `sqlite3_serialize` (`patches/colmap-database-serialize.patch`, `cw_map_db`). GLOMAP runs in its own worker (`src/glomap-worker.ts`, wasm64 for large scenes). Its relative poses go to `src/glomap-relpose-pool.ts` (wasm32 instances in workers, each pair's PoseLib RANSAC seeded on its own); positioning and bundle adjustment go to the WebGPU solvers of the COLMAP worker (`src/positioning-worker.ts`, `src/bundle-worker.ts`) through the same descriptors. `readColmapBinary` and `fromColmapModel` (`src/colmap-files.ts`) turn GLOMAP's files into a `Reconstruction`.

Point colours: natively `--image_path` makes GLOMAP call `Reconstruction::ExtractColorsForAllImages`, the mean over a point's observations of `Bitmap::InterpolateBilinear(x − 0.5, y − 0.5)` (FreeImage's bottom-up rows: valid for 0 ≤ x′ < W − 1 and 0 < y′ ≤ H − 1), rounded. SIFT extraction samples each keypoint that way (`Features.colorSamples`) and `pointColor` averages them, for both mappers.

The smoke test (CI, Node) maps a synthetic ring through `glomap mapper`, then checks each hand-over against a plain run: relative poses through `gl_relpose` give the same points and poses within 1.7e-6° (Ceres orders a Schur group's parameter blocks by address, so a different allocation history moves the last bits); positioning and bundle adjustment solved by the double-precision references give a largest difference of 0° and 1.3e-8 in camera centre.

## Native gate: Truck (Tanks and Temples), 251 photos

The database of the native PERF-GS reference run `recon_ref/cpu1` (COLMAP 4.2.1 CPU SIFT and matching, 31,375 pairs verified), mapped three ways and compared with that run's `glomap.exe` output (Windows, CUDA build of GLOMAP 1.2.0):

| | `glomap.exe` (reference) | `glomap_run`, this code natively on Linux | GLOMAP in Chrome |
| --- | --- | --- | --- |
| Relative poses filtered (inliers < 30) | 5,068 | 5,068 | 5,068 |
| Relative rotations filtered (> 10°), two passes | 652, 26 | 670, 32 | |
| Tracks before / after filtering | 131,067 / 71,805 | 130,892 / 71,752 | |
| Registered, points | 251, 59,053 | 251, 59,261 | 251, 59,469 |
| Cameras within the similarity: centre median, rotation median | | 248 of 251: 0.14 %, 0.07° | 248 of 251: 0.32 %, 0.13° (largest 0.35°) |
| Relative rotations, median | | 0.015° | 0.014° |

The other three cameras (000111, 000112, 000182) move between any two runs. Exact equality is not to be had across standard libraries: GLOMAP iterates `std::unordered_map`s (whose order differs between MSVC, libstdc++ and libc++), draws its positioning start from `std::uniform_real_distribution`, breaks ties near ±π with `rand()`, and Ceres orders parameter blocks within a Schur group by address.

Stage times, `glomap.exe` on the workstation's threads against Chrome (relative poses in 12 workers, positioning and bundle adjustment on WebGPU):

| Stage | `glomap.exe` | Chrome |
| --- | --- | --- |
| Relative poses, 12,261 pairs | 21.7 s | 19.8 s |
| Track establishment | 2.9 s | 8.0 s |
| Global positioning | 50.6 s | 2.9 s |
| Bundle adjustment, three rounds | 118.3 s | 14.7 s |
| Retriangulation | 43.9 s | 32.0 s (its five points-only adjustments on WebGPU, 2.6 s in the worker; the rest is COLMAP's triangulation, track completion and merging on one thread) |
| Last bundle adjustments | 191 s | 5.8 s |
| In all | 430.2 s | 86.7 s |

Retriangulation's first points-only adjustment (76,992 points, 581,938 observations) needs the WebGPU solver's scaled point blocks (docs/gpu-bundle-adjustment.md): without them the double-float solver stops after 31 successful steps on a NaN model decrease (an underflowing 3 x 3 determinant), Ceres in wasm solves it again in about 69 s, and the stage takes 94.0 s. Per stage now, from the worker's log stamps: correspondence graph and triangulation 11.7 s, the first completion and merging of tracks 8.1 s, the five adjustments 2.6 s, completion, merging and filtering between them 9.4 s. Natively on one thread (`glomap_run` with timers, the same database): cache and triangulation 5.8 s, completion and merging 1.7 s, the adjustments in Ceres 16.5 s, completion, merging and filtering between them 3.2 s, 29.4 s in all.

Bundle adjustment check on a dumped problem of that run (`ba_6`, after retriangulation: 250 frames, 58,978 points, 512,852 observations): Ceres natively 81 iterations, 1.512534e5 → 1.444595e5; the double-precision reference 81 iterations, 151,253.35596 → 144,459.46333; the WebGPU solver 81 iterations (79 successful), → 144,459.46333 (6e-14 relative), in 4.0 s. GLOMAP's tracks can hold a point twice in one image (10,679 such observations here); the GPU's Schur assembly takes both orders of such a pair in the frame's diagonal block, without which its steps differed from the first iteration.

## The fold on Truck

All three models above, and three of the four other native reference runs (`cpu2`, `cpu3`, `gpu2`), share a failure on Truck: against the published Truck model, 75 to 78 cameras (frames 68 to 110, 163 to 181 and 239 to 251) are turned by about 179°, while relative rotations elsewhere agree to 0.15°. Only `gpu1` (SiftGPU features) is right, within 0.09 % and 0.08°. The fold comes with the pair set, not with GLOMAP: in the browser, COLMAP 4.2.1's global mapper on every verified pair turns 76 cameras (73 with SIMPLE_RADIAL cameras per image) by about 176°. Verifying only best-matched partners (the demo's default above 300 pairs) poses every camera with either mapper:

| Truck, 251 photos, Chrome | Pairs verified | Time | Poses against the published model | Points |
| --- | --- | --- | --- | --- |
| GLOMAP, partners | 812 | 85.9 s in all: SIFT 20.9 s, matching 11.1 s, GLOMAP 51.6 s (retriangulation 19.7 s), undistortion about 4 s | 251 posed, rotation 0.09° median and 0.18° largest, position 0.11 % and 0.45 % | 57,267 |
| GLOMAP, partners, SIFT on WebGPU (docs/sift-gpu.md) | 814 | SIFT 8.7 s, matching 10.7 s, GLOMAP 52.2 s | 251 posed, rotation 0.087° and 0.17°, position 0.11 % and 0.45 % | 56,248 |
| The same, retriangulation's adjustments run to the end on WebGPU | 814 | SIFT and matching 18.9 s, verification 1.6 s, GLOMAP 38.3 s (retriangulation 17.7 s), undistortion 2.6 s: 63.7 s from the photos | 251 posed, rotation 0.087° and 0.17°, position 0.107 % and 0.45 % | 56,245 |
| GLOMAP with Ceres in WebAssembly, partners | 812 | GLOMAP 1,121 s | the same | 57,271 |
| COLMAP 4.2.1 global mapper, every pair | 31,375 | verification 417 s, mapper 85 s | 76 cameras turned by about 176° | 60,671 |
