import type { GlomapModule } from "../wasm/glomap-jspi.mjs";
export declare const RELPOSE_CAMERA = 16, RELPOSE_IMAGE = 18, RELPOSE_PAIR = 4, RELPOSE_RESULT = 8;
/** To a relative-pose worker: the pair's cameras and matches; features travel once per job and worker. */
export interface RelposeRequest {
    id: number;
    job: number;
    cameras: Float64Array;
    img1: {
        key: number;
        xy?: Float64Array;
    };
    img2: {
        key: number;
        xy?: Float64Array;
    };
    /** n × 2, column-major (GLOMAP's Eigen::MatrixXi). */
    matches: Int32Array;
}
export interface RelposeReply {
    id: number;
    result?: Float64Array;
    error?: string;
}
/** Starts the pool (no-op when it has this many workers), so that the workers load while GLOMAP reads the database. */
export declare function warmRelposePool(size: number): void;
/** Estimates the pairs at a descriptor address in the pool; false declines (GLOMAP then estimates them itself). */
export declare function solveRelposeInWorkers(m: GlomapModule, descriptor: number, log: (line: string) => void): Promise<boolean>;
