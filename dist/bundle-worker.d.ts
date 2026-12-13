import { readBundleProblem, type BundleHeap } from "./bundle-adjustment.ts";
/**
 * Reads the problem from the module, solves it and writes the solution back; declines (false) if
 * it cannot, so that Ceres takes over. `mode`: 1 on the GPU, 2 the double-precision reference on
 * the CPU, 3 on the GPU with each problem also solved on the CPU and compared.
 */
/** Set by a request with dumpBundles: receives a copy of each problem before it is solved. */
export declare let bundleDump: ((p: ReturnType<typeof readBundleProblem>) => void) | null;
export declare function setBundleDump(f: typeof bundleDump): void;
export declare function solveBundleInWorker(m: BundleHeap, descriptor: number, log: (line: string) => void, mode?: number): Promise<boolean>;
/** Gets the worker's device and compiles the solver's pipelines, ahead of bundle adjustment. */
export declare function warmBundleGpu(): void;
