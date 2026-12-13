# GLOMAP 1.2.0 in the browser

`mapper: "glomap"` maps as PERF-GS's front end does natively (`src/trainer/frontend/reconstruction/pipeline.py`):

1. `colmap feature_extractor`: COLMAP SIFT, a SIMPLE_RADIAL camera per image, focal 1.2 × the larger side, no prior.
2. `colmap exhaustive_matcher`: every pair matched (here on WebGPU) and verified (COLMAP 4.2.1's two-view estimation, in the pair workers of the JSPI builds).
3. A copy of the database without its `descriptors` and `pose_priors` tables, whose COLMAP 4 schemas GLOMAP's COLMAP cannot read.
4. `glomap mapper --database_path … --image_path … --output_path sparse`: GLOMAP 1.2.0 (0edb1b8) on the COLMAP it pins (c5f9cef, 3.13.0.dev0) and PoseLib 2.0.5 (7e9f5f5), default options.
5. `colmap image_undistorter --output_type COLMAP` on `sparse/0` (`src/undistort.ts`, in the demo).

## How it is built

`native/glomap` builds the mapper alone, in the JSPI jobs (`GLOMAP=1`), against the variant's prefix (Eigen 3.4, glog 0.7.1, Ceres 2.2 with Eigen's sparse Cholesky, SQLite 3.46):

| File | Role |
| --- | --- |
| `build.sh` | Checks out the three pinned commits, applies `patches/colmap` and `patches/glomap`, builds `glomap{64}-jspi.{mjs,wasm}` and a Node build for the smoke test |
| `entry/CMakeLists.txt` | PoseLib 2.0.5 from source (its own umbrella header), COLMAP's util, math, geometry, sensor, scene, optim, estimators, sfm and the incremental pipeline's options, GLOMAP without its executables |
| `entry/web.cc` | `gl_run(db, size)`: the database bytes into MEMFS, the two tables dropped, `glomap mapper`, the `sparse/0` files back (`gl_res_file`) |
| `entry/mapper.h` | `global_mapper.cc`'s mapper command on default options (`ONLY_POINTS` positioning), shared with the native reference `glomap_run` |
| `entry/stubs.cc` | The FreeImage `Bitmap` calls of point colour extraction (never reached: colours are computed in JavaScript) |
| `patches/glomap/glomap-no-cholmod.patch` | Eigen's `SimplicialLLT` for the L1 solver and rotation averaging, without SuiteSparse |
| `patches/glomap/glomap-single-thread.patch` | One Ceres thread when WebAssembly has no threads (natively: the cores) |
| `patches/colmap/colmap-inline-thread-pool.patch` | COLMAP's `ThreadPool` runs tasks inline and `GetEffectiveNumThreads` is 1 without threads |

COLMAP 4.2.1's verification stops at option 12 (`kVerifyOnly`) and hands its database over through `sqlite3_serialize` (`patches/colmap-database-serialize.patch`, `cw_map_db`). GLOMAP runs in its own worker (`src/glomap-worker.ts`, wasm64 for large scenes); `readColmapBinary` and `fromColmapModel` (`src/colmap-files.ts`) turn its files into a `Reconstruction`.

Point colours: natively `--image_path` makes GLOMAP call `Reconstruction::ExtractColorsForAllImages`, the mean over a point's observations of `Bitmap::InterpolateBilinear(x − 0.5, y − 0.5)` (FreeImage's bottom-up rows: valid for 0 ≤ x′ < W − 1 and 0 < y′ ≤ H − 1), rounded. SIFT extraction now samples each keypoint that way (`Features.colorSamples`) and `pointColor` averages them, for both mappers.

## Native gate: Truck (Tanks and Temples), 251 photos

`glomap_run` (this build, natively on Linux, 2 cores) on the database of the native PERF-GS reference run `recon_ref/cpu1` (COLMAP 4.2.1 CPU SIFT and matching), against that run's `glomap.exe` output (Windows, CUDA build of GLOMAP 1.2.0):

| | `glomap.exe` (reference) | `glomap_run` (this build) |
| --- | --- | --- |
| Relative poses filtered (inliers < 30) | 5,068 | 5,068 |
| Relative rotations filtered (> 10°), two passes | 652, 26 | 670, 32 |
| Tracks before / after filtering | 131,067 / 71,805 | 130,892 / 71,752 |
| Global positioning | 59 iterations, 3.517e6 → 97.4 | 60 iterations, 3.522e6 → 96.5 |
| Last bundle adjustment, final cost | 1.4458e5 | 1.4413e5 |
| Registered, points | 251, 59,053 | 251, 59,261 |

Cameras: 248 of 251 within 0.14 % (median) of the camera spread and 0.07° of each other after a similarity; relative rotations agree to 0.015° (median). Exact equality is not to be had across standard libraries: GLOMAP iterates `std::unordered_map`s (whose order differs between MSVC, libstdc++ and libc++), draws its positioning start from `std::uniform_real_distribution` and breaks ties near ±π with `rand()`.

Both models, and three of the four other native reference runs (`cpu2`, `cpu3`, `gpu2`), share a failure of GLOMAP 1.2.0 on Truck: against the published Truck model, 75 to 78 cameras (frames 68 to 110, 163 to 181 and 239 to 251) are turned by about 179°, while relative rotations elsewhere agree to 0.15°. Only `gpu1` (SiftGPU features) is right, within 0.09 % and 0.08°. The fold comes with the pair set, not with GLOMAP: in the browser, COLMAP 4.2.1's global mapper on every verified pair turns 76 cameras (73 with SIMPLE_RADIAL cameras per image) by about 176°, and both mappers pose every camera within 0.2° when only best-matched partners are verified (the demo's default above 300 pairs).
