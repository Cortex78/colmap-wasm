export interface ColmapModule {
  HEAPU8: Uint8Array;
  HEAPF32: Float32Array;
  HEAPF64: Float64Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  _cw_error(): number;
  _cw_extract(rgb: number, width: number, height: number): number;
  _cw_keypoints(): number;
  _cw_descriptors(): number;
  _cw_map_begin(width: number, height: number): number;
  _cw_map_option(key: number, value: number): number;
  _cw_map_image(name: number, keypoints: number, n: number): number;
  _cw_map_matches(a: number, b: number, matches: number, n: number): number;
  /** A Promise in the JSPI builds. */
  _cw_map_run(seed: number): number | Promise<number>;
  _cw_res_camera(): number;
  /** Per input index: focal length, principal point, radial distortion (4 doubles). */
  _cw_res_intrinsics(): number;
  /** After a run with map option 12 (verification only): the database's SQLite bytes and their size. */
  _cw_map_db(): number;
  _cw_map_db_size(): number;
  _cw_res_poses(): number;
  _cw_res_num_points(): number;
  _cw_res_points(): number;
  _cw_res_tracks_size(): number;
  _cw_res_tracks(): number;
  _cw_map_end(): void;
  /** Two-view geometry of one pair from packed options, cameras, keypoints and matches (native/entry/web.cc). */
  _cw_two_view(calibrated: number, options: number, cameras: number, points1: number, n1: number, points2: number, n2: number, matches: number, numMatches: number, result: number, inliers: number): number;
  /** Packed sizes: 0 options, 1 camera, 2 result (doubles). */
  _cw_two_view_sizes(which: number): number;
  UTF8ToString(ptr: number): string;
  stringToNewUTF8(s: string): number;
}
export default function createModule(options?: {
  print?: (s: string) => void;
  printErr?: (s: string) => void;
  onAbort?: (what: unknown) => void;
  locateFile?: (path: string, prefix: string) => string;
  /** JSPI builds: solves the positioning problem at a descriptor address (native/entry/web.cc). */
  positioningSolver?: (descriptor: number) => Promise<boolean>;
  /** JSPI builds: estimates the two-view geometries of the pairs at a descriptor address (native/entry/web.cc). */
  pairSolver?: (descriptor: number) => Promise<boolean>;
  /** JSPI builds: solves the bundle adjustment problem at a descriptor address (native/entry/web.cc). */
  baSolver?: (descriptor: number) => Promise<boolean>;
  /** Any build: solves the bundle adjustment problem at a descriptor address before returning. */
  baSolverSync?: (descriptor: number) => boolean;
  /** The module's wasm bytes, in place of fetching them. */
  wasmBinary?: ArrayBuffer | Uint8Array;
}): Promise<ColmapModule>;
