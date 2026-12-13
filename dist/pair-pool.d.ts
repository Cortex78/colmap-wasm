import type { Heap } from "./positioning.ts";
/** Packed sizes in doubles (native/entry/web.cc: kTwoViewOptionValues, kCameraValues, kTwoViewResultValues). */
export declare const TWO_VIEW_OPTIONS = 24, TWO_VIEW_CAMERA = 24, TWO_VIEW_RESULT = 96;
/** A message to a pair worker. Keypoints travel once per worker and job, keyed by their address. */
export interface PairRequest {
    id: number;
    job: number;
    calibrated: boolean;
    options: Float64Array;
    cameras: Float64Array;
    img1: {
        key: number;
        xy?: Float32Array | Float64Array;
    };
    img2: {
        key: number;
        xy?: Float32Array | Float64Array;
    };
    matches: Uint32Array;
}
export interface PairReply {
    id: number;
    result?: Float64Array;
    inliers?: Uint32Array;
    error?: string;
}
/** Starts the pool (no-op when it has this many workers), so that the workers load while COLMAP prepares. */
export declare function warmPairPool(size: number): void;
/**
 * Estimates the tasks at a descriptor address (native/entry/web.cc) in the pool and writes the
 * results into the module's memory; false declines (COLMAP then estimates the pairs itself).
 */
export declare function solvePairsInWorker(m: Heap, descriptor: number, log: (line: string) => void): Promise<boolean>;
