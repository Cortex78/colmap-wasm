import { type BundleProblem, type BundleSummary } from "./bundle-adjustment.ts";
type Pipes = Record<"obs" | "point" | "frame" | "shared" | "pair" | "back" | "model" | "gmax", GPUComputePipeline> & {
    bgl: GPUBindGroupLayout;
};
/** Compiles the solver's pipelines (and the dense solver's) once per device. */
export declare function prepareBundleGpu(device: GPUDevice): Promise<Pipes>;
/** Why the GPU solver cannot take a problem, or null if it can. */
export declare function bundleGpuUnsupported(p: BundleProblem): string | null;
/**
 * The GPU's view of a problem: observations with a variable block, grouped by frame and by
 * variable point; frame blocks and shared camera columns; pairs of blocks sharing points.
 */
export declare function bundleGpuStructure(p: BundleProblem): {
    readonly error: `frame block of ${number} columns`;
    L?: undefined;
    obs?: undefined;
    no?: undefined;
    n?: undefined;
    nsh?: undefined;
    shOff?: undefined;
    wb?: undefined;
    frameCols?: undefined;
    frameCam?: undefined;
    meta?: undefined;
    offsets?: undefined;
    npairs?: undefined;
    entries?: undefined;
    frStart?: undefined;
    ptStart?: undefined;
} | {
    readonly error: `${number} shared camera columns`;
    L?: undefined;
    obs?: undefined;
    no?: undefined;
    n?: undefined;
    nsh?: undefined;
    shOff?: undefined;
    wb?: undefined;
    frameCols?: undefined;
    frameCam?: undefined;
    meta?: undefined;
    offsets?: undefined;
    npairs?: undefined;
    entries?: undefined;
    frStart?: undefined;
    ptStart?: undefined;
} | {
    L: import("./bundle-adjustment.ts").BundleLayout;
    obs: number[];
    no: number;
    n: number;
    nsh: number;
    shOff: number;
    wb: number;
    frameCols: number[][];
    frameCam: Int32Array<ArrayBuffer>;
    meta: Uint32Array<ArrayBuffer>;
    offsets: number[];
    npairs: number;
    entries: number;
    frStart: Uint32Array<ArrayBuffer>;
    ptStart: Uint32Array<ArrayBuffer>;
    readonly error?: undefined;
};
export interface BundleGpuOptions {
    log?: (line: string) => void;
    /** Steps of iterative refinement of the reduced system's solution (default 1). */
    refine?: number;
}
/** The solver of solveBundleCpu with its heavy stages on `device`; writes the solution into `p`. */
export declare function solveBundleGpu(p: BundleProblem, device: GPUDevice, o?: BundleGpuOptions): Promise<BundleSummary>;
export {};
