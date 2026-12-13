import { type PositioningProblem, type SolveSummary } from "./positioning.ts";
/** Centre pairs that share a track, and the observation pairs that couple them. */
export declare function buildStructure(p: PositioningProblem): {
    csrPt: Uint32Array<ArrayBuffer>;
    csrCam: Uint32Array<ArrayBuffer>;
    pairs: Uint32Array<ArrayBuffer>;
    npairs: number;
    entries: number;
};
/**
 * Compiles the solver's pipelines (in parallel) and the centre solver's, once per device; later calls
 * share the result. The worker calls it when it gets its device, so that compilation is done before
 * COLMAP reaches global positioning.
 */
export declare function preparePositioningGpu(device: GPUDevice): Promise<{
    evalCost: GPUComputePipeline;
    evalWrite: GPUComputePipeline;
    obs: GPUComputePipeline[];
    point: GPUComputePipeline[];
    cam: GPUComputePipeline[];
    pair: GPUComputePipeline;
    backPoint: GPUComputePipeline;
    backObs: GPUComputePipeline;
    norms: GPUComputePipeline;
    update: GPUComputePipeline;
}>;
export interface GpuSolveOptions {
    log?: (line: string) => void;
    /** Called after the first assembly with the centre system and its right-hand side, for checks. */
    debug?: (S: Float64Array, gc: Float64Array) => void;
    /** Where the centre system is factorised: on the GPU in double-float (default), or on the CPU in f64. */
    centreSolve?: "gpu" | "cpu";
    /** Also solve each centre system on the CPU and measure both solutions against a reference refined in double-double. */
    check?: boolean;
    /** Steps of iterative refinement of each GPU centre solve, with residuals in quad-float (default 1). */
    centreRefine?: number;
}
/** The solver of solvePositioningCpu with its heavy stages on `device`; writes the solution into `p`. */
export declare function solvePositioningGpu(p: PositioningProblem, device: GPUDevice, o?: GpuSolveOptions): Promise<SolveSummary>;
