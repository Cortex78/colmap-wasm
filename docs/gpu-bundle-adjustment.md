# Bundle adjustment on the GPU

Specification of the WebGPU bundle adjustment solver for COLMAP 4.2.1's global mapper, written to take the steps Ceres 2.2 takes, so that its result can be checked against COLMAP's on the same input. It covers every bundle adjustment the global mapper runs: the fixed-rotation and joint stages of iterative bundle adjustment, the point-only refinements inside retriangulation (`IterativeGlobalRefinement`, redundant points included), and the final adjustment.

## The problem (COLMAP `estimators/bundle_adjustment_ceres.cc`)

`native/patches/colmap-external-bundle-adjuster.patch` adds `BundleAdjustmentOptions::external_solver` and an `ExternalBundleAdjuster`, which `CreateDefaultBundleAdjuster` builds in place of `DefaultBundleAdjuster` when the solver is set and the problem has a supported form. It records the problem `DefaultBundleAdjuster` would build, as flat arrays (`BundleAdjustmentProblem`), with the same choices:

- Residual blocks: per observation in a configured image (`AddImageWithTrivialFrame`, skipping ignored points and tracks shorter than `min_track_length`), then per configured variable or constant point, its observations in images outside the configuration, with their poses constant (`AddPointToProblem`). Residual `r = ImgFromCam(K, q X + t) - xy`, zero when the depth is under machine epsilon.
- Frames: constant when `refine_rig_from_world` is off or the configuration fixes the frame; otherwise a quaternion manifold and three free translations, or with `constant_rig_from_world_rotation` the translations only. Rotations of parameterized frames normalised, as `ParameterizeRigsAndFrames` does (in the copy, so that a declined problem leaves the reconstruction untouched).
- Cameras: constant if the options refine no intrinsic or the configuration fixes the camera, or the camera is seen only through images outside the configuration; otherwise the focal length, principal point and extra parameters free as the options say (metadata parameters never).
- Points: constant if `refine_points3D` is off, if the track is longer than its observations in the problem, or if the configuration says so.
- Gauge: two cameras from world (`FixGaugeWithTwoCamsFromWorld`): the first frame constant, the largest coordinate of the second frame's baseline held. When that fails COLMAP fixes three points instead; the external adjuster then declines.
- Supported form: trivial frames (one camera per frame), cameras SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL or RADIAL, no pose priors, Levenberg-Marquardt without non-monotonic steps or inner iterations. Anything else, and any problem the solver declines, goes to Ceres unchanged.

The global mapper's options: Huber loss (scale 1), `function_tolerance 1e-5`, `gradient_tolerance 1e-10`, `parameter_tolerance 1e-8`, 200 iterations, focal length and extra parameters refined, tracks of 3 views and more. Retriangulation's refinements: trivial loss, `gradient_tolerance 1` (0.1 below ten frames, with ten times smaller tolerances and twice the iterations), 50 iterations, poses and intrinsics constant, so only points move.

## The minimiser (Ceres 2.2 `trust_region_minimizer.cc`, `levenberg_marquardt_strategy.cc`, `corrector.cc`)

As for global positioning (docs/gpu-positioning.md), without bounds and so without a line search:

1. Cost `F = 1/2 sum rho(|r|^2)` over the residual blocks with a variable parameter block; blocks whose parameters are all constant add a fixed cost to Ceres' reports only.
2. Robust correction (Huber, and trivially the trivial loss): first-order, residual and Jacobian rows scaled by `sqrt(rho')`.
3. Jacobians in the tangent spaces: point `A M` (`A = d(x, y)/dP_c`, `M` the rotation); rotation `-2 A [M X]_x` (Eigen quaternion manifold, left multiplication `q' = q(delta) q`, angle `2 |delta|`); translation `A`; camera parameters by the model.
4. Jacobi scaling from the iteration-zero Jacobian, `1 / (1 + |column|)`; LM diagonal `clamp(squared columns of the scaled Jacobian, 1e-6, 1e32)` refreshed after each accepted step; `D^2 = diag / radius`.
5. Step: `(J^T J + D^2) y = J^T r`, step `-y`, `delta = -y * scaling`; model decrease `-(J step) . (r + J step / 2)`; invalid if not positive (ten in a row end in FAILURE).
6. Candidate: Ceres' `Plus` (quaternions `q(delta) q` without renormalisation), cost there.
7. Tests in Ceres' order: parameter tolerance after one success (ambient norms over the variable blocks), function tolerance (stops without taking the step), quality `> 1e-3`; radius update as for positioning. Between iterations: iteration limit, gradient tolerance after a successful step (`|x - Plus(x, -g)|_inf`), minimum radius.

## The linear step

Points are eliminated (3 by 3 blocks); the reduced camera system holds, per frame, a block of columns (its tangent components, then the free parameters of a camera only that frame uses, at most 8) and the columns of the cameras several frames share (at most 4 in all). With `Jb`, `Jsh`, `Jp` the scaled corrected Jacobian rows of an observation for its frame block, the shared columns and its point:

- Per point: `H = sum Jp^T Jp + D_p^2`, `b_p = sum Jp^T r`, `C = sum Jsh^T Jp`; per observation `z = Jp H^-1 b_p`, `Z = Jp H^-1 C^T`.
- Frame block: `S_ii = sum Jb^T Jb + D^2`, right-hand side `sum Jb^T (r - z)`, block-by-shared `sum Jb^T (Jsh - Z)`.
- Pairs of blocks sharing points: `S_ij -= sum over shared points of Jb_a^T G Jb_b`, `G = Jp_a H^-1 Jp_b^T` (2 by 2).
- Shared columns: `sum Jsh^T (Jsh - Z) + D^2`, right-hand side `sum Jsh^T (r - z)`.
- Back-substitution per point: `y_p = H^-1 (b_p - sum Jp^T (Jb y_b + Jsh y_sh))`.

## Where it runs (`src/bundle-adjustment-gpu.ts`, `src/dense-solve-gpu.ts`)

Everything on the GPU is double-float (pairs of f32, about 48 bits; src/centre-solve-gpu.ts checks the device's float pairs). The frames' rotation matrices and translations and the camera parameters come from the CPU, which keeps them in f64 and applies `Plus` to them; the points stay on the GPU. Per iteration:

1. After an accepted step only: per observation, the residual, Jacobians and cost at the new state, stored scaled (`obsKernel`).
2. Per point, H, its inverse, `b_p`, `C`, then `z` and `Z` per observation (`pointKernel`); per frame, one thread per entry of its block, right-hand side, gradient and block-by-shared entries, and its share of the shared columns (`frameKernel`, `sharedKernel`); per pair of blocks, their coupling (`pairKernel`).
3. Blocked Cholesky of the reduced system in double-float, forward and back substitution, one step of iterative refinement with residuals in quad-float from the double-float matrix (`dense-solve-gpu.ts`).
4. The CPU reads the reduced solution and the gradient, forms the candidate frames and cameras in f64; the GPU back-substitutes the points, forms the candidate points and the model decrease and candidate cost (`backPoint`, `modelKernel`).

Double-float numbers carry single precision's exponent range (about 1e-38 to 3e38), where a double reaches 1e-308. Each point's damped 3 x 3 block is therefore scaled by a power of two (exact) to a largest diagonal entry in [1, 2) before its cofactors and determinant are formed, and the inverse scaled back. Without it the determinant, cubic in the entries, of a small or nearly singular block (a far point, or a short baseline once the trust region has grown to 1e16) underflows or loses its low word, and every step from then on has a NaN model decrease: on the first refinement of GLOMAP's retriangulation on Truck (76,992 points, 581,938 observations) the solver stopped that way after 31 successful steps, at every radius down to 6e-4.

### Points only (retriangulation's refinements)

When every frame and camera is held, the problem is a set of independent 3 x 3 systems coupled only by the shared trust region. The worker tries WebGPU first and, if that fails, `solvePointsCpu`, which is `solveBundleCpu` specialised to that case: the same arithmetic in the same order (bit for bit its steps, costs and terminations, test/bundle-adjustment.test.ts), without the reduced camera system, point by point over each point's observations, with the sums that span all observations (cost, model decrease) formed per observation and added in observation order. Ceres takes the problem only if both decline.

On that first refinement (trivial loss, 50 iterations, Chrome): Ceres in wasm about 69 s; `solveBundleCpu` 132.6 s; `solvePointsCpu` 7 to 9 s, with the same 50 iterations and final cost 1523732.2010018607; WebGPU 1.0 s, final cost 2.3e-11 relative from it, points within 6e-13 relative at the 99.9th percentile (median 8e-15). The two points that differ more, by up to 0.56 relative, are among the four that drift beyond 1,000 units along a degenerate ray, which the filter after the refinement removes.

## Integration

`native/entry/web.cc`: map option 10 sets the external solver; the JSPI builds call `Module.baSolver(descriptor)` while wasm is suspended (any build calls `Module.baSolverSync`, which must solve before returning). The worker (`src/bundle-worker.ts`) reads the problem, solves it on WebGPU and writes it back, or declines (no device, unsupported loss or shape, or a failed solve), and Ceres solves it; a points-only problem that fails on WebGPU goes to `solvePointsCpu` before Ceres. Option 10 values: 1 WebGPU, 2 the double-precision reference on the CPU (`solveBundleCpu`), 3 WebGPU with each problem also solved on the CPU and compared. `reconstruct(..., { bundleAdjustment: "gpu" })` on a `-jspi` variant.

## Gates and results

- Reference against Ceres (test/wasm-smoke.mjs, every build): each bundle adjustment of the mapper on the synthetic scene solved in JavaScript beside Ceres, which continues with its own result. Initial and final costs agree with Ceres' brief reports to their six printed digits, with the same iteration counts (Ceres leaves out of its count the iteration that meets the function tolerance), and the same terminations. Solving with the reference instead of Ceres gives the same accuracy against the true cameras.
- WebGPU against the reference (tests/gpu_bundle.js on the port mirror; synthetic rings of 12 and 40 frames, a shared SIMPLE_RADIAL camera or one per frame, fixed rotations, trivial and Huber losses, and 5 % of the points seen twice in one frame as GLOMAP's tracks allow): the same iterations and terminations, final costs within 2e-14 relative, frames, cameras and points within 6e-14.
- Mip-NeRF 360 Garden, 185 photos (RTX desktop GPU, Chrome, `-jspi`, positioning and bundle adjustment on WebGPU, verification and calibration in 12 workers): iterative bundle adjustment 8.1 s (98 s in Ceres on one thread), 1.06 million observations per adjustment, 0.5 to 1.6 s each; retriangulation and refinement 38.9 s, mostly triangulation and track merging in wasm. 185 cameras, median position 0.00047 and largest 0.0013 of the camera spread from the published model, rotations 0.045 and 0.08 degrees, 147,563 points: the result of the Ceres run.
- Mip-NeRF 360 Kitchen, 279 photos (64-bit `-jspi` build, same setup): iterative bundle adjustment 17.9 s (333 to 383 s in Ceres), 2.5 million observations per adjustment, the joint stage 20 iterations in about 6 s; retriangulation and refinement 131.5 s (465 to 530 s). 279 cameras, rotations 0.114 and 0.20 degrees, positions 0.158 % and 0.40 % of the camera spread, 288,379 points (288,378 with Ceres).
