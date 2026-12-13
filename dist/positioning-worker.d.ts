import { type Heap } from "./positioning.ts";
/** One device per worker (positioning and bundle adjustment), with the adapter's largest buffer limits (a problem can take hundreds of MB). */
export declare function gpuDevice(): Promise<GPUDevice | null>;
/**
 * Reads the problem from the module, solves it and writes the solution back. Declines (false)
 * if no solve succeeds, so that Ceres takes over.
 */
export declare function solveInWorker(m: Heap, descriptor: number, log: (line: string) => void, mode?: number): Promise<boolean>;
/** Gets the worker's device and starts compiling the solver's pipelines, ahead of global positioning. */
export declare function warmPositioningGpu(): void;
