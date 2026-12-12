// Messages between the main thread and src/worker.ts.

import type { Features, PairMatches } from "./types.ts";

export type WorkerRequest =
  | { kind: "extract"; id: number; data: Blob; mask?: Blob }
  | {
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
}

export type WorkerMessage = FeaturesMessage | MapMessage | { kind: "log"; text: string } | { kind: "error"; text: string };
