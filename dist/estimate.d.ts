import type { Features, ImageInput, PairMatches, Progress, Reconstruction } from "./types.ts";
/** Builds of COLMAP (see native/build.sh): 64 = Memory64, simd = 128-bit SIMD, mt = pthreads. */
export type Variant = "" | "64" | "-simd" | "-simd-mt" | "64-simd-mt" | "-jspi" | "64-jspi";
/**
 * Whether the `-jspi` builds run here: they need JavaScript Promise Integration
 * (Chrome 137+), through which global positioning can wait on a GPU solver.
 */
export declare function supportsJSPI(): boolean;
/**
 * Whether the threaded builds can run here: they share their memory between
 * workers, which browsers allow only on cross-origin isolated pages.
 */
export declare function supportsThreads(): boolean;
/** Linear solvers for global positioning (COLMAP uses the first). */
export declare const positioningSolvers: readonly ["sparse_schur", "iterative_schur", "cgnr", "sparse_normal_cholesky"];
/**
 * Whether this browser runs wasm64 (Memory64): Chrome 133+ and Firefox 134+, not
 * Safari. Then `reconstruct` can use the wasm64 build, which may use up to 16 GB.
 */
export declare function supportsMemory64(): boolean;
/**
 * Default worker count: one per core but one, at most 6, and fewer on devices
 * with little memory (each SIFT worker holds a few hundred MB on large images).
 */
export declare function defaultWorkers(): number;
export interface ExtractOptions {
    /** Masks aligned with the images (0 = ignore), as COLMAP's `--ImageReader.mask_path`. */
    masks?: (Blob | null | undefined)[];
    /**
     * Images with an alpha channel: "ignore" (default, as COLMAP: colours as stored, alpha dropped) or
     * "mask" (composited over black, no keypoint on a pixel that is not fully opaque).
     */
    alpha?: "ignore" | "mask";
    /** Parallel workers (default: `defaultWorkers()`). */
    workers?: number;
    onProgress?: (done: number, total: number) => void;
    signal?: AbortSignal;
    /** The build that extracts (default the wasm32 one; `-simd` is the same SIFT with SIMD). */
    variant?: Variant;
    /**
     * "cpu" (default): COLMAP's SIFT in WebAssembly, as `colmap feature_extractor` without a GPU.
     * "gpu": SiftGPU's CUDA path on WebGPU (src/sift-gpu.ts), as `feature_extractor` with
     * `use_gpu 1` (PERF-GS's default on a CUDA machine); `workers` defaults to 2 there.
     */
    sift?: "cpu" | "gpu";
}
/** COLMAP SIFT (CPU defaults, as `colmap feature_extractor`) on every image. */
export declare function extractFeatures(images: ImageInput[], options?: ExtractOptions): Promise<Features[]>;
export interface MapOptions {
    /**
     * The mapper: COLMAP 4.2.1's global mapper ("colmap", the default), or GLOMAP 1.2.0 on COLMAP
     * 3.13.0.dev0 ("glomap"), as PERF-GS runs it (`glomap mapper` on the verified database, without
     * its descriptors and pose_priors tables). "glomap" maps with the -jspi builds (`supportsJSPI()`):
     * verification in COLMAP's worker, then GLOMAP in its own; `cameraModel` defaults to
     * "simple_radial_per_image" there, as `colmap feature_extractor` makes the cameras. Of the other
     * options it takes `seed` (verification only: GLOMAP seeds itself as natively), `memory64`,
     * `variant`, `pairWorkers` (verification and GLOMAP's relative poses), `externalPositioning` and
     * `centreSolve` (GLOMAP's global positioning), `bundleAdjustment` (GLOMAP's) and `verbose`.
     */
    mapper?: "colmap" | "glomap";
    /** Seed for every RANSAC and the mapper (default 0): the same input gives the same cameras. */
    seed?: number;
    /**
     * Map with the wasm64 build (up to 16 GB instead of 4 GB). `true` needs a
     * browser with Memory64 (`supportsMemory64()`); `"auto"` uses it where there
     * is one. Default `false`: the wasm32 build, which is faster.
     */
    memory64?: boolean | "auto";
    /**
     * At most this many tracks enter global positioning and bundle adjustment,
     * the longest first (COLMAP `GlobalMapperOptions::keep_max_num_tracks`;
     * GLOMAP's guide suggests about 1000 per image). Bounds memory and time.
     */
    maxTracks?: number;
    /** Stop selecting tracks once every image has this many (`track_required_tracks_per_view`). */
    tracksPerView?: number;
    /** Iterations of the global positioning solver (COLMAP default 100). */
    positioningIterations?: number;
    /** Rounds of bundle adjustment (`ba_num_iterations`, COLMAP default 3). */
    bundleIterations?: number;
    /**
     * The build to map with; overrides `memory64`. The `-mt` builds need
     * `supportsThreads()`, the `64` builds `supportsMemory64()`.
     */
    variant?: Variant;
    /** Threads for verification and the mapper on the `-mt` builds (default: the cores, up to 16). */
    threads?: number;
    /** Linear solver of global positioning (default `sparse_schur`, as COLMAP). */
    positioningSolver?: (typeof positioningSolvers)[number];
    /** Keep the positioner's custom Schur ordering, which COLMAP drops when a seed is set. */
    positioningOrdering?: boolean;
    /** Ceres full reports (time per solver stage) and COLMAP's detailed log. */
    verbose?: boolean;
    /**
     * Cameras: one SIMPLE_PINHOLE shared by all images (default), a SIMPLE_RADIAL camera per image
     * (as `colmap feature_extractor` makes them without EXIF), one SIMPLE_RADIAL shared, or a
     * SIMPLE_PINHOLE per image.
     */
    cameraModel?: "simple_pinhole" | "simple_radial_per_image" | "simple_radial" | "simple_pinhole_per_image";
    /**
     * `-jspi` builds: bundle adjustment outside Ceres, on WebGPU in double-float ("gpu"), with the
     * double-precision reference on the CPU ("cpu", slow), or on WebGPU with each problem also solved
     * on the CPU and compared ("check"). A problem the GPU solver does not take goes to Ceres.
     */
    bundleAdjustment?: "gpu" | "cpu" | "check";
    /** `-jspi` builds: offer global positioning to the worker's external solver (see worker-jspi.ts). */
    externalPositioning?: boolean;
    /**
     * External solver on WebGPU: factorise the centre systems on the GPU in double-float ("gpu", the
     * default), on the CPU in f64 ("cpu"), or on the GPU with every system also solved on the CPU and
     * compared ("check", slow; for tests).
     */
    centreSolve?: "gpu" | "cpu" | "check";
    /**
     * `-jspi` builds: workers for geometric verification and the relative poses of view-graph
     * calibration (each pair in its own wasm32 instance; the same results as in the mapping worker).
     * "auto": the cores less two, at most 12; 0 keeps them in the mapping worker.
     */
    pairWorkers?: number | "auto";
    /** COLMAP's log lines (verification, calibration and mapper stages). */
    onLog?: (line: string) => void;
    signal?: AbortSignal;
}
export declare function reconstruct(names: string[], features: Features[], matches: PairMatches[], options?: MapOptions): Promise<Reconstruction>;
export interface EstimateOptions extends Omit<MapOptions, "onLog" | "signal"> {
    /** Image pairs to match (default: all pairs; see `sequentialPairs` for video frames). */
    pairs?: [number, number][];
    masks?: (Blob | null | undefined)[];
    workers?: number;
    onProgress?: (p: Progress) => void;
    onLog?: (line: string) => void;
    signal?: AbortSignal;
}
export interface EstimateResult {
    reconstruction: Reconstruction;
    features: Features[];
    /** Raw matches (before geometric verification). */
    matches: PairMatches[];
    /** Milliseconds per stage. */
    timings: {
        features: number;
        matching: number;
        mapping: number;
    };
}
/** Cameras and sparse points of a set of images, COLMAP-style, in the browser. */
export declare function estimatePoses(images: ImageInput[], options?: EstimateOptions): Promise<EstimateResult>;
