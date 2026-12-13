import type { Features, PairMatches } from "./types.ts";
export type WorkerRequest = {
    kind: "extract";
    id: number;
    data: Blob;
    mask?: Blob;
    alpha?: "mask";
} | {
    kind: "map";
    width: number;
    height: number;
    names: string[];
    keypoints: Float32Array[];
    matches: PairMatches[];
    seed: number;
    /** Global mapper options by key (native/entry/web.cc MapOption); <= 0 keeps COLMAP's default. */
    options?: number[];
};
export interface FeaturesMessage extends Features {
    kind: "features";
    id: number;
}
export interface MapMessage {
    kind: "model";
    registered: number;
    /** focal, cx, cy */
    camera: Float64Array;
    /** Per input image: focal, cx, cy, radial distortion k (0 for SIMPLE_PINHOLE); zeros if unregistered. */
    intrinsics: Float64Array;
    /** Per input image: registered (0/1), R (row-major, world → camera), t. */
    poses: Float64Array;
    /** Per point: x, y, z, mean reprojection error. */
    points: Float64Array;
    /** Per point: track length, then (image, keypoint) pairs. */
    tracks: Int32Array;
    /** Verification only (map option 12): the SQLite database, as `colmap exhaustive_matcher` leaves it. */
    database?: Uint8Array;
}
/** To the GLOMAP worker (glomap-worker.ts): `glomap mapper` on a database. */
export interface GlomapRequest {
    kind: "glomap";
    database: Uint8Array;
    verbose?: boolean;
    /** Workers for the relative poses (src/glomap-relpose-pool.ts); 0 keeps them in GLOMAP's worker. */
    relposeWorkers?: number;
    /** Global positioning outside Ceres (src/positioning-worker.ts): 1 WebGPU, 2 CPU, 3 WebGPU checked on the CPU; 0 Ceres. */
    positioning?: number;
    /** Bundle adjustment outside Ceres (src/bundle-worker.ts), the same modes; 0 Ceres. */
    bundleAdjustment?: number;
    /** Post each bundle adjustment problem as read, before it is solved ({ kind: "bundle" }), for tests. */
    dumpBundles?: boolean;
}
/** From the GLOMAP worker: the number of registered images and the model as COLMAP's binary files. */
export interface GlomapMessage {
    kind: "glomap";
    registered: number;
    cameras: Uint8Array;
    images: Uint8Array;
    points3D: Uint8Array;
}
export type WorkerMessage = FeaturesMessage | MapMessage | GlomapMessage | {
    kind: "log";
    text: string;
} | {
    kind: "error";
    text: string;
} | {
    kind: "bundle";
    problem: unknown;
};
