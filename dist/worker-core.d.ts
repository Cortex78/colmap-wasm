import type { ColmapModule } from "../wasm/colmap.mjs";
type CreateModule = typeof import("../wasm/colmap.mjs").default;
/**
 * Solves the positioning problem at a descriptor address (native/entry/web.cc); false declines.
 * `mode` is the request's external positioning option (1: centre systems on the GPU, 2: on the
 * CPU, 3: on the GPU, each also solved on the CPU and compared).
 */
export type PositioningSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void, mode: number) => Promise<boolean>;
/** Solves the bundle adjustment problem at a descriptor address (native/entry/web.cc); false declines. `mode` as option 10. */
export type BundleSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void, mode: number) => Promise<boolean>;
/** Estimates the two-view geometries of the pairs at a descriptor address (native/entry/web.cc); false declines. */
export type PairSolver = (m: ColmapModule, descriptor: number, log: (line: string) => void) => Promise<boolean>;
/**
 * Serves requests on this worker with the given build of COLMAP; on the JSPI builds,
 * `positioningSolver` is offered global positioning when the request enables it, and `warm` is
 * called when such a request arrives (to prepare the solver while COLMAP verifies the matches).
 */
export declare function serve(createModule: CreateModule, positioningSolver?: PositioningSolver, warm?: () => void, pairs?: {
    solve: PairSolver;
    warm: (workers: number) => void;
}, bundle?: {
    solve: BundleSolver;
    warm: () => void;
}): void;
export {};
