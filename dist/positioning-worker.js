// The external positioning solver of the JSPI workers: WebGPU where the worker has an adapter,
// else the double-precision reference on the CPU.
import { readProblem, solvePositioningCpu, writeSolution } from "./positioning.js";
import { preparePositioningGpu, solvePositioningGpu } from "./positioning-gpu.js";
let device = null;
/** One device per worker (positioning and bundle adjustment), with the adapter's largest buffer limits (a problem can take hundreds of MB). */
export function gpuDevice() {
    device ??= (async () => {
        const gpu = navigator.gpu;
        const adapter = await gpu?.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter)
            return null;
        const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
        const dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
        // Compile the solver's pipelines now, while COLMAP is still matching and verifying.
        preparePositioningGpu(dev).catch(() => { });
        return dev;
    })().catch(() => null);
    return device;
}
const describe = (r) => `cost ${r.initialCost.toExponential(6)} -> ${r.finalCost.toExponential(6)}, ${r.iterations} iterations ` +
    `(${r.successful} successful), ${r.termination}, ${r.seconds.total.toFixed(1)} s (` +
    (r.gpuCentreSolve ? `assembly and centre solve on the GPU ${r.seconds.schur.toFixed(1)} s, ${r.fallbacks} CPU fallbacks, ` +
        `CPU centre solve ${r.seconds.cholesky.toFixed(1)} s)` :
        `assembly ${r.seconds.schur.toFixed(1)} s, centre solve ${r.seconds.cholesky.toFixed(1)} s)`);
/**
 * Reads the problem from the module, solves it and writes the solution back. Declines (false)
 * if no solve succeeds, so that Ceres takes over.
 */
export async function solveInWorker(m, descriptor, log, mode = 1) {
    const p = readProblem(m, descriptor);
    log(`external positioning: ${p.centers.length / 3} centres, ${p.points.length / 3} points, ${p.scales.length} observations`);
    const dev = await gpuDevice();
    if (dev) {
        try {
            const r = await solvePositioningGpu(p, dev, { log, centreSolve: mode === 2 ? "cpu" : "gpu", check: mode === 3 });
            log(`external positioning on WebGPU: ${describe(r)}`);
            if (Number.isFinite(r.finalCost)) {
                writeSolution(m, descriptor, p);
                return true;
            }
        }
        catch (e) {
            log(`external positioning on WebGPU failed (${e instanceof Error ? e.message : String(e)}); solving on the CPU`);
        }
    }
    const q = readProblem(m, descriptor);
    const r = await solvePositioningCpu(q);
    log(`external positioning on the CPU: ${describe(r)}`);
    if (!Number.isFinite(r.finalCost))
        return false;
    writeSolution(m, descriptor, q);
    return true;
}
/** Gets the worker's device and starts compiling the solver's pipelines, ahead of global positioning. */
export function warmPositioningGpu() {
    void gpuDevice();
}
//# sourceMappingURL=positioning-worker.js.map