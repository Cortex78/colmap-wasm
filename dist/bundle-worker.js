// The external bundle adjustment solver of the JSPI workers: WebGPU where the worker has an
// adapter and the problem has a supported form; otherwise it declines and Ceres solves it.
import { bundlePointsOnly, readBundleProblem, solveBundleCpu, solvePointsCpu, writeBundleSolution } from "./bundle-adjustment.js";
import { bundleGpuUnsupported, prepareBundleGpu, solveBundleGpu } from "./bundle-adjustment-gpu.js";
import { gpuDevice } from "./positioning-worker.js";
const termination = ["CONVERGENCE", "NO_CONVERGENCE", "FAILURE"];
const describe = (r) => `cost ${r.initialCost.toExponential(6)} -> ${r.finalCost.toExponential(6)} (rms ${Math.sqrt(r.initialCost / r.residuals).toFixed(4)} -> ` +
    `${Math.sqrt(r.finalCost / r.residuals).toFixed(4)} px), ${r.iterations} iterations (${r.successful - 1} successful), ` +
    `${termination[r.termination]}: ${r.message}, ${r.seconds.total.toFixed(2)} s (evaluation ${r.seconds.evaluate.toFixed(2)}, ` +
    `assembly and factorisation ${r.seconds.assemble.toFixed(2)}, step ${r.seconds.solve.toFixed(2)})`;
/**
 * Reads the problem from the module, solves it and writes the solution back; declines (false) if
 * it cannot, so that Ceres takes over. `mode`: 1 on the GPU, 2 the double-precision reference on
 * the CPU, 3 on the GPU with each problem also solved on the CPU and compared.
 */
/** Set by a request with dumpBundles: receives a copy of each problem before it is solved. */
export let bundleDump = null;
export function setBundleDump(f) { bundleDump = f; }
export async function solveBundleInWorker(m, descriptor, log, mode = 1) {
    // A module that writes -2 in the termination slot takes a partial solution (termination 3): the
    // state after the successful steps, for Ceres to finish from (GLOMAP's hook; COLMAP's declines).
    const acceptsPartial = m.HEAPF64[descriptor / 8 + 32] === -2;
    const tIn = performance.now();
    const p = readBundleProblem(m, descriptor);
    bundleDump?.(readBundleProblem(m, descriptor));
    const head = `external bundle adjustment: ${p.frameMode.length} frames, ${p.pointConstant.length} points, ${p.obsPoint.length} observations`;
    if (mode === 2) {
        const r = solveBundleCpu(p);
        log(`${head}, on the CPU: ${describe(r)}`);
        if (r.termination === 2 || !Number.isFinite(r.finalCost))
            return false;
        writeBundleSolution(m, descriptor, p, r);
        return true;
    }
    // Points only (every frame and camera held, as in retriangulation): on the GPU first; if that
    // fails, each point as its own 3 x 3 system in double precision with Ceres' steps (bit for bit
    // Ceres' result), before Ceres itself.
    if (bundlePointsOnly(p)) {
        const why = bundleGpuUnsupported(p);
        const dev = why ? null : await gpuDevice();
        if (dev) {
            try {
                const r = await solveBundleGpu(p, dev);
                if (r.termination !== 2 && Number.isFinite(r.finalCost)) {
                    writeBundleSolution(m, descriptor, p, r);
                    log(`${head}, points only on WebGPU: ${describe(r)}; ${((performance.now() - tIn) / 1000).toFixed(2)} s in the worker`);
                    return true;
                }
                log(`${head}, points only on WebGPU: ${describe(r)}`);
            }
            catch (e) {
                log(`${head}: WebGPU solve failed (${e instanceof Error ? e.message : String(e)})`);
            }
        }
        const q = readBundleProblem(m, descriptor);
        const r = solvePointsCpu(q);
        if (r.termination === 2 || !Number.isFinite(r.finalCost)) {
            log(`${head}, points only on the CPU: ${describe(r)}`);
            return false;
        }
        writeBundleSolution(m, descriptor, q, r);
        log(`${head}, points only on the CPU: ${describe(r)}; ${((performance.now() - tIn) / 1000).toFixed(2)} s in the worker`);
        return true;
    }
    const why = bundleGpuUnsupported(p);
    const dev = why ? null : await gpuDevice();
    if (!dev) {
        log(`${head}: ${why ?? "no WebGPU device"}, solving with Ceres`);
        return false;
    }
    try {
        const r = await solveBundleGpu(p, dev);
        log(`${head}, on WebGPU: ${describe(r)}`);
        if (mode === 3) {
            const q = readBundleProblem(m, descriptor);
            const c = solveBundleCpu(q);
            let dp = 0, dx = 0;
            for (let i = 0; i < p.frames.length; i++)
                dp = Math.max(dp, Math.abs(p.frames[i] - q.frames[i]));
            for (let i = 0; i < p.points.length; i++)
                dx = Math.max(dx, Math.abs(p.points[i] - q.points[i]));
            log(`  check on the CPU: ${describe(c)}; largest difference: frames ${dp.toExponential(2)}, points ${dx.toExponential(2)}, ` +
                `final cost ${(r.finalCost / c.finalCost - 1).toExponential(2)} relative`);
        }
        if (r.termination === 2 && acceptsPartial && r.successful > 1 && Number.isFinite(r.finalCost) && r.finalCost < r.initialCost) {
            log(`  ${r.message} after ${r.successful - 1} successful steps: Ceres finishes from that state`);
            writeBundleSolution(m, descriptor, p, { ...r, termination: 3 });
            return true;
        }
        if (r.termination === 2 || !Number.isFinite(r.finalCost))
            return false;
        writeBundleSolution(m, descriptor, p, r);
        return true;
    }
    catch (e) {
        log(`${head}: WebGPU solve failed (${e instanceof Error ? e.message : String(e)}), solving with Ceres`);
        return false;
    }
}
/** Gets the worker's device and compiles the solver's pipelines, ahead of bundle adjustment. */
export function warmBundleGpu() {
    void gpuDevice().then((d) => d && prepareBundleGpu(d).catch(() => { }));
}
//# sourceMappingURL=bundle-worker.js.map