export interface GlomapModule {
  HEAPU8: Uint8Array;
  HEAPF64: Float64Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  _gl_error(): number;
  /** Option for the next run: 0 verbose, 1 relative-pose workers (relposeSolver), 2 positioningSolver, 3 baSolver. */
  _gl_option(key: number, value: number): number;
  /** `glomap mapper` on an SQLite database's bytes; the number of registered images, -1 on error (a Promise in JSPI builds). */
  _gl_run(db: number, size: number): number | Promise<number>;
  /** The model's files: 0 cameras.bin, 1 images.bin, 2 points3D.bin. */
  _gl_res_file(which: number): number;
  _gl_res_file_size(which: number): number;
  _gl_end(): void;
  /** One pair's relative pose (for the workers of relposeSolver); 0 if estimated. */
  _gl_relpose(cameras: number, points1: number, points2: number, n: number, out: number): number;
  /** Sizes in doubles: 0 a packed camera, 1 an image table entry, 2 a pair table entry, 3 a result. */
  _gl_relpose_sizes(which: number): number;
  UTF8ToString(ptr: number): string;
}
export default function createModule(options?: {
  print?: (s: string) => void;
  printErr?: (s: string) => void;
  onAbort?: (what: unknown) => void;
  locateFile?: (path: string, prefix: string) => string;
  /** Estimates the relative poses at a descriptor address elsewhere (JSPI builds, option 1); false declines. */
  relposeSolver?: (descriptor: number) => Promise<boolean>;
  /** Global positioning at a descriptor address outside Ceres (JSPI builds, option 2); false declines. */
  positioningSolver?: (descriptor: number) => Promise<boolean>;
  /** Bundle adjustment at a descriptor address outside Ceres (JSPI builds, option 3); false declines. */
  baSolver?: (descriptor: number) => Promise<boolean>;
}): Promise<GlomapModule>;
