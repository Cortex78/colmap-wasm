# Global positioning on the GPU

Specification of a WebGPU solver for COLMAP 4.2.1's global positioning, written to reproduce the steps Ceres 2.2 takes with `SPARSE_SCHUR`, so that its result can be checked against COLMAP's on the same input.

## The problem (COLMAP `estimators/global_positioning.cc`)

Unknowns: one centre `c_i` per constrained frame, one position `X_j` per track of at least 3 views (`min_num_view_per_track`), one scale `s_k` per observation.

- Start: `c_i = 100 * U(-1, 1)^3`, `X_j = 100 * U(-1, 1)^3` from COLMAP's seeded PRNG; `s_k = 1` (`generate_scales = true`). The solver takes these values from the wasm module, so the random draws never need reproducing.
- Residual of observation `k` (camera `i`, point `j`): `r_k = d_k - s_k (X_j - c_i)`, where `d_k` is the unit ray of the keypoint, rotated into the world frame by the camera's rotation from rotation averaging (`BATAPairwiseDirectionCostFunctor`).
- Loss: Huber with `a = 0.1` (`b = a^2 = 0.01`), scaled by `w = 0.5` for cameras without a prior focal length (`ScaledLoss`), else `w = 1`. Cost `F = 1/2 * sum_k w * rho(|r_k|^2)`, with `rho(z) = z` for `z <= b` and `2 a sqrt(z) - b` above.
- Bounds: `s_k >= 1e-5`. The first scale is held constant (scale gauge). Nothing fixes the translation gauge.
- Rig residuals (`RigBATA...`) are outside this solver; a problem that has them stays on Ceres.

## The minimiser (Ceres 2.2 `trust_region_minimizer.cc`, `levenberg_marquardt_strategy.cc`, `corrector.cc`)

Options as COLMAP sets them: `max_num_iterations = 100`, `function_tolerance = 1e-5`; Ceres defaults otherwise: `initial_trust_region_radius = 1e4`, `max_trust_region_radius = 1e16`, `min_relative_decrease = 1e-3`, `min_lm_diagonal = 1e-6`, `max_lm_diagonal = 1e32`, `jacobi_scaling = true`, `parameter_tolerance = 1e-8`, `gradient_tolerance = 1e-10`, monotonic steps.

1. Robust correction. With Huber, `rho'' <= 0` everywhere, so Ceres uses the first-order corrector: residual and Jacobian rows scaled by `sqrt(w * rho'(z))`, where `rho'(z) = 1` inside and `a / sqrt(z)` outside.
2. Jacobian. `dr/dc_i = s I`, `dr/dX_j = -s I`, `dr/ds_k = -(X_j - c_i)`.
3. Jacobi scaling, fixed at iteration 0 from the corrected Jacobian: per column `sigma = 1 / (1 + |column|)`. The three columns of a centre (or a point) have the same norm, so `sigma` is one number per centre, per point and per scale.
4. LM diagonal, recomputed after each accepted step and reused after a rejected one: `diag = clamp(squared column norms of the scaled Jacobian, 1e-6, 1e32)`, `D^2 = diag / radius`.
5. Step: solve `(J^T J + D^2) y = J^T r` in scaled variables; `delta = -sigma * y`. Model decrease `m = -(J y') . (r + J y' / 2)` with `y' = -y`; the step is invalid if `m <= 0`.
6. Bounds: the problem is constrained, so an Armijo line search (sufficient decrease `1e-4`, contraction between `1e-3` and `0.6`, at most 20 steps; on failure the full step is kept) runs along `delta` from step length 1, each trial point projected onto `s >= 1e-5`. Each new trial step minimises the polynomial through the cost and its slope along `delta` at step 0, the current trial and the previous one (degree 3, then 5), over the contraction interval: at its critical points, the interval's ends and middle, and the samples inside it.
7. Tests, in Ceres' order: parameter tolerance (after one success) `|x' - x| <= 1e-8 (|x| + 1e-8)`; function tolerance `|F - F'| <= 1e-5 F`, which stops without taking the step; then step quality `rho = (F - F') / m`.
8. Accept if `rho > 1e-3`: `radius = min(1e16, radius / max(1/3, 1 - (2 rho - 1)^3))`, decrease factor back to 2. Reject: `radius /= factor`, `factor *= 2`. Stop at 100 iterations (accepted and rejected), at a gradient max norm of `1e-10` or a radius below `1e-32`.

## The linear step in two eliminations

Per observation `k`, with `q = w rho'` (robust weight), `u = X_j - c_i`, scales `sigma_c`, `sigma_X`, `sigma_s`:

- `alpha = q s^2`; centre block `alpha sigma_c^2 I`, point block `alpha sigma_X^2 I`, centre-point block `-alpha sigma_c sigma_X I`.
- Scale couplings `h_c = -q s sigma_c sigma_s u`, `h_X = q s sigma_X sigma_s u`, scale block `H_s = q sigma_s^2 |u|^2`.
- Right-hand side `b_c = q s sigma_c r`, `b_X = -q s sigma_X r`, `b_s = -q sigma_s u . r`.

First elimination, the scale of each observation (all but the fixed one), with `g = 1 / (H_s + D_s^2)`: subtract `g h h^T` from the 6 by 6 centre-point block and `g h b_s` from its right-hand side. Each observation then adds a full 3 by 3 block to its centre (`C_i`), its point (`A_j`) and one coupling block `B_k`.

Second elimination, each point (points share no residual): `A_j + D_X^2 I` is a 3 by 3 positive definite block; for every pair of observations `k, l` of track `j`, `S[i_k, i_l] -= B_k (A_j + D_X^2)^-1 B_l^T`, and the centre right-hand side loses `B_k (A_j + D_X^2)^-1 g_X_j`.

The centre system `S y_c = g_c` is dense, `3 n_c` unknowns (Garden 555, Kitchen 837), and singular in translation but for the LM damping, so it is solved in double precision. Back-substitution: `y_X_j = (A_j + D_X^2)^-1 (g_X_j - sum_k B_k^T y_c)`, `y_s_k = g (b_s - h_c . y_c - h_X . y_X)`.

These are Ceres' steps; only the order of the sums differs. On the GPU, `S` is assembled in single precision, which can leave its translation directions slightly indefinite once the trust region is large; a penalty `1e-6 * mean(diag S)` on the three translation directions (in scaled variables, `1 / sigma_c` per centre) keeps the factorisation definite and changes no residual, since a common translation of all centres and points leaves every residual as it is.

## Work per iteration and where it runs

| Stage | Size (Garden, Kitchen) | Where |
|---|---|---|
| Residuals, weights, cost | per observation (1.3 M, about 2.5 M) | GPU, one thread per observation |
| Scale elimination, point and centre blocks | per observation, reduced per point and per centre | GPU |
| Point elimination into `S` | sum over tracks of length squared | GPU, accumulated per centre pair |
| Centre solve | dense, 555 and 837 unknowns | GPU, blocked Cholesky in double-float; CPU in double precision as the fallback |
| Back-substitution, candidate cost, line search | per point and per observation | GPU |

## The centre solve on the GPU (`src/centre-solve-gpu.ts`)

Precision. The centre system is factorised and solved in double-float arithmetic: a value is a pair of f32, `hi + lo` with `|lo| <= ulp(hi) / 2`, which carries about 48 significand bits against 53 for f64. Single precision with iterative refinement was the first design and was set aside: refinement converges only while `cond(S) * u < 1`, with `u = 6e-8` in f32, and the centre system is near singular in translation (the damping and the penalty below are all that hold it), so its condition number reaches 1e7 and more as the trust region grows. A double-float factorisation costs about twenty f32 operations per multiply-add, small at these sizes (`n^3 / 3`, 2e8 multiply-adds for Kitchen), and is backward stable, but its forward error, about `cond * 2^-48`, is some ten to thirty times that of an f64 factorisation. One step of iterative refinement removes it: the residual `g - A y` is formed in quad-float (four f32, about 96 bits) from the exact entries of `A` (`S` is f32, the penalty entries are products of two f32), the correction is solved with the double-float factor, and `y` is updated. The error then falls to the storage precision of `y` (a few `1e-15`) while `cond * 2^-48 < 1`, which is below the error of the f64 path for every condition number above about 100.

Measured against a reference that refines the f64 solution with double-double residuals (`src/centre-reference.ts`, 106 bits) on the same matrix, largest relative error (max norm):

| Systems | f64 Cholesky | GPU, no refinement | GPU, one refinement step |
|---|---|---|---|
| random SPD, n = 555 and 837, cond 1e2 to 3e7 | 1.1e-14 to 5.2e-9 | 9.3e-14 to 7.3e-8 | 7.7e-16 to 7.8e-15 |
| synthetic positioning, 60 centres, 79 systems | 1.7e-10 | 9.6e-9 | 2.7e-15 |
| Garden, 86 systems of 555 | 1.1e-10 | | 2.3e-15 |
| Kitchen, 55 systems of 837 | 9.2e-10 | | 2.1e-15 |

With the three translation directions removed the figures are the same to two digits, so the differences are not a gauge artefact. A second refinement step brings the worst random case to 1.1e-15 and is not used.

Error-free transformations. Two-sum (Knuth, six operations) and two-product, either through `fma` (exact when the compiler emits a fused multiply-add) or through Dekker's splitting by `4097` (exact when the compiler does not contract `a * b + c`). Both hold only if the shader compiler neither reassociates nor contracts float expressions, which WGSL does not promise and which a backend (DXC on D3D12, Metal, SPIR-V drivers) could break. `checkFloatPairs` therefore tests both product forms and two-sum on 4096 random pairs spread over forty binades on the device in use, and `createCentreSolver` takes the first exact product form, or refuses the device, in which case the solver factorises on the CPU as before.

Kernels, blocked right-looking Cholesky with 32 by 32 blocks, in one compute pass:

- `prepare`: the trace of `S` and the translation penalty `mu = 1e-6 * trace / n`.
- `load`: the lower triangle of the symmetric part, formed exactly (`two-sum` of `S[r][c]` and `S[c][r]`, then halved), plus the penalty on entries of the same axis, `a * b` with `a = f32(mu * f32(1 / |w|^2))` and `b = f32(w_r * w_c)`, `w = f32(1 / sigma_c)`: two correctly rounded f32 products whose product is exact in double-float, so the CPU path (`centreMatrixF64`) and the reference form the same matrix bit for bit.
- per block column: `potrf` factorises the diagonal block in workgroup memory (one workgroup); `trsm` solves each row below it against the block (one thread per row); `syrk` subtracts the block column's outer product from the trailing lower triangle in 16 by 16 tiles.
- `solve`: forward and back substitution in one workgroup.
- refinement (a second module and layout): `residual`, one workgroup per row, the quad-float sum of the row's exact terms reduced across the workgroup; `correct`, the substitution for the correction and `y += d`.
- `finish`: the solution in f32 and the centre step `-sigma_c y_c`, 4 values per centre.

A pivot that is not positive sets a flag; that iteration then reads `S` back and factorises it on the CPU in f64, and when that fails too, the trust region shrinks as in Ceres. The option `centreSolve: "check"` also solves every system on the CPU and measures both solutions against the double-double reference, with and without the translation directions.

## One submission per iteration

Each Levenberg-Marquardt iteration is one GPU submission and one readback, in this order: the update of the step accepted in the previous iteration and the cost at the new state; the LM diagonal (after an accepted step) and the assembly; the centre factorisation and substitution; the back-substitution of points and scales with the model cost and slope; the cost and slope at the full step, which is the line search's first sample; the parameter and step norms at the full step. The readback holds the partial sums of each, copied between passes (they share one buffer), the pivot flag and the centre step. A full step that passes the Armijo test then needs nothing more from the GPU before the next iteration; a shorter step costs one round trip per extra sample and one for its norms. Two uniform slots let the update (step length `alpha`) and the cost at the new state (`evalAlpha = 0`) share the submission with the next assembly. The pipelines are compiled once per device, in parallel, when a map request enables the external solver, so the compilation overlaps COLMAP's geometric verification.

## Recording the problem without building Ceres'

When the external solver can take the problem (it is set, centres, points and scales are all optimised, and no posed image belongs to a rig), `AddPoint3DToProblem` records each observation (centre, point, scale, ray, loss weight) and adds nothing to Ceres' problem. If the solver declines, the recorded observations are added in the same order, with the same cost functions, losses and bounds, so Ceres solves exactly the problem it would have built (the smoke test checks that a declined problem gives bit-identical poses). Building and destroying Ceres' problem took 4 s of Garden's positioning stage and 13 s of Kitchen's.

## Integration with the wasm module

The positioner's problem lives inside COLMAP's mapper, which runs synchronously in wasm, and WebGPU work is asynchronous. A patch gives `GlobalPositionerOptions` an `external_solver` callback that receives the problem as flat arrays (centres, points, scales, observation indices, rays, weights, the fixed scale) and writes the solution back; COLMAP then converts the centres to poses and continues with its own filters, bundle adjustment and retriangulation. In the browser the callback is an `EM_ASYNC_JS` import, suspended through JavaScript Promise Integration (Chrome 137+), which needs native wasm exceptions (`-fwasm-exceptions`) so that no JavaScript frame sits between the exported `cw_map_run` and the import. Builds without JSPI keep Ceres; the callback declines when no GPU solver is registered.

## Gates

- G1, stage split. Pass: the JSPI builds with the callback declining give the same poses as the builds without it, and the initial cost computed in JavaScript from the exported arrays equals Ceres' initial cost to 1e-12 relative.
- G2, double-precision JavaScript reference of the steps above. Pass: final cost within 1e-6 relative of Ceres on the CI synthetic scene and on Garden's exported problem, a similar iteration count, and the same poses after bundle adjustment.
- G3, WebGPU kernels. Pass: each kernel equals G2 to single-precision accuracy on random problems.
- G4, centre solve timed per iteration.
- G5, Garden and Kitchen in Chrome. Pass: the same registered cameras, rotation and position errors against the published models within 0.01 degree and 0.01 % of the Ceres results, and positioning at least 5 times faster than iterative Schur on 16 threads: Garden at most 32 s (163 s now), Kitchen at most 88 s (442 s now).

Gates of the centre solve on the GPU (December 2026):

- G0, design: the sections above (double-float factorisation, error-free transformations checked on the device, one submission per iteration).
- G1, kernels on random SPD matrices in Chrome: the factorisation's backward error stays at 2e-17 to 6e-17 (f64: 2e-18 to 4e-18) for condition numbers 1e2 to 3e7; with one refinement step the forward error is at most 7.8e-15, below the f64 Cholesky's for every condition number above 100 (table above). A matrix that is not positive definite in f64 sets the pivot flag.
- G2, real systems: on every system of a Garden run (86) and a Kitchen run (55), the GPU solution differs from the f64 one by at most 1.1e-10 and 9.2e-10 (pass at 1e-9), and that difference is the f64 solution's own error: against the double-double reference the GPU's is at most 2.3e-15. No CPU fallback.
- G3, integration: positioning stage Garden 5.8 s (target 15 s, 30.1 s before), Kitchen KITCHEN_GP (target 20 s, 56.7 s before), the truck sample in the published demo 1.5 s (target 3 s, 8.6 s before); the same poses and points as every earlier run.
- G4: published in the demo, measured there on the truck sample, and written up here, in the README and in the port's notes.
