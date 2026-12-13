/** Heap views of a COLMAP module, as the worker sees them. */
export interface Heap {
    HEAPF64: Float64Array;
    HEAPU32: Uint32Array;
}
export interface PositioningProblem {
    centers: Float64Array;
    points: Float64Array;
    scales: Float64Array;
    obsCenter: Uint32Array;
    obsPoint: Uint32Array;
    obsDir: Float64Array;
    obsWeight: Float64Array;
    fixedScale: number;
    lossScale: number;
    scaleLowerBound: number;
    maxIterations: number;
    functionTolerance: number;
}
/** Copies the problem out of the module's memory (descriptor layout: native/entry/web.cc). */
export declare function readProblem(m: Heap, descriptor: number): PositioningProblem;
/** Writes centres, points and scales back for COLMAP to continue with. */
export declare function writeSolution(m: Heap, descriptor: number, p: Pick<PositioningProblem, "centers" | "points" | "scales">): void;
/** Cost 1/2 sum w rho(|r|^2), with Huber rho, at the given state. */
export declare function positioningCost(p: PositioningProblem, c?: Float64Array<ArrayBufferLike>, X?: Float64Array<ArrayBufferLike>, s?: Float64Array<ArrayBufferLike>): number;
/** A line-search sample: step x, cost f and the cost's slope g along the direction there. */
export interface Sample {
    x: number;
    f: number;
    g: number;
}
/**
 * Ceres' step-size choice for its Armijo search with CUBIC interpolation: the polynomial through
 * the samples' values and slopes (degree 3, or 5 with a previous sample), minimised on [lo, hi]
 * at its critical points, the interval's ends and middle, and the samples inside it.
 */
export declare function interpolatedStep(samples: Sample[], lo: number, hi: number): number;
/**
 * Ceres' projected Armijo search (sufficient decrease 1e-4, CUBIC interpolation, contraction
 * between 1e-3 and 0.6, at most 20 iterations); `trial` evaluates the projected point at a step.
 * Returns the step and its cost; on failure, Ceres keeps the full step.
 */
export declare function armijo(cost: number, slope: number, dirMax: number, trial: (a: number) => Sample | Promise<Sample>): Promise<{
    step: number;
    f: number;
}>;
export interface SolveSummary {
    initialCost: number;
    finalCost: number;
    iterations: number;
    successful: number;
    termination: string;
    seconds: {
        total: number;
        schur: number;
        cholesky: number;
    };
    /** GPU solver only: whether the centre systems were factorised on the GPU, CPU fallbacks, largest checked difference. */
    gpuCentreSolve?: boolean;
    fallbacks?: number;
    check?: {
        gpu: number;
        gpuFree: number;
        f64: number;
        f64Free: number;
        diff: number;
        steps: number;
    };
}
/**
 * Levenberg-Marquardt with Jacobi scaling, projected Armijo line search and the trust-region
 * updates of Ceres 2.2; each step solved exactly by eliminating the scales, then the points,
 * then a dense Cholesky factorisation of the centre system. Writes the solution into `p`.
 */
export declare function solvePositioningCpu(p: PositioningProblem, log?: (s: string) => void, debug?: (S: Float64Array, gc: Float64Array) => void): Promise<SolveSummary>;
