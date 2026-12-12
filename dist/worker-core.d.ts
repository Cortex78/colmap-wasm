type CreateModule = typeof import("../wasm/colmap.mjs").default;
/** Serves requests on this worker with the given build of COLMAP. */
export declare function serve(createModule: CreateModule): void;
export {};
