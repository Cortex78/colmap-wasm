type Pipelines = Record<"load" | "potrf" | "trsm" | "syrk" | "solve" | "residual" | "correct", GPUComputePipeline> & {
    bgl: GPUBindGroupLayout;
};
/** Checks the device's float pairs and compiles the pipelines, once per device. */
export declare function prepareDenseSolver(device: GPUDevice): Promise<Pipelines>;
export interface DenseSolver {
    /** Encodes the factorisation of S, the solve of S y = V[rhs] into V[y] and `refine` refinement steps. */
    encode(enc: GPUCommandEncoder): void;
    /** info[0] = 1 if the factorisation met a non-positive pivot. */
    info: GPUBuffer;
    destroy(): void;
}
/**
 * A solver of S (n x n, double-float, in `S`) against vectors in `V` at the given offsets (in
 * double-float elements): rhs, y, and two scratch vectors of n.
 */
export declare function createDenseSolver(device: GPUDevice, n: number, S: GPUBuffer, V: GPUBuffer, at: {
    rhs: number;
    y: number;
    rr: number;
    d: number;
}, refine?: number): Promise<DenseSolver>;
export {};
