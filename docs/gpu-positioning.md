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
| Centre solve | dense, 555 and 837 unknowns | CPU, double precision Cholesky; GPU if it costs more than the rest |
| Back-substitution, candidate cost, line search | per point and per observation | GPU |

## Integration with the wasm module

The positioner's problem lives inside COLMAP's mapper, which runs synchronously in wasm, and WebGPU work is asynchronous. A patch gives `GlobalPositionerOptions` an `external_solver` callback that receives the problem as flat arrays (centres, points, scales, observation indices, rays, weights, the fixed scale) and writes the solution back; COLMAP then converts the centres to poses and continues with its own filters, bundle adjustment and retriangulation. In the browser the callback is an `EM_ASYNC_JS` import, suspended through JavaScript Promise Integration (Chrome 137+), which needs native wasm exceptions (`-fwasm-exceptions`) so that no JavaScript frame sits between the exported `cw_map_run` and the import. Builds without JSPI keep Ceres; the callback declines when no GPU solver is registered.

## Gates

- G1, stage split. Pass: the JSPI builds with the callback declining give the same poses as the builds without it, and the initial cost computed in JavaScript from the exported arrays equals Ceres' initial cost to 1e-12 relative.
- G2, double-precision JavaScript reference of the steps above. Pass: final cost within 1e-6 relative of Ceres on the CI synthetic scene and on Garden's exported problem, a similar iteration count, and the same poses after bundle adjustment.
- G3, WebGPU kernels. Pass: each kernel equals G2 to single-precision accuracy on random problems.
- G4, centre solve timed per iteration.
- G5, Garden and Kitchen in Chrome. Pass: the same registered cameras, rotation and position errors against the published models within 0.01 degree and 0.01 % of the Ceres results, and positioning at least 5 times faster than iterative Schur on 16 threads: Garden at most 32 s (163 s now), Kitchen at most 88 s (442 s now).
