import type { Camera, Features, Reconstruction } from "./types.ts";
/** Unit quaternion (w, x, y, z) of a row-major rotation matrix. */
export declare function quaternion(R: ArrayLike<number>): [number, number, number, number];
/**
 * The reconstruction as COLMAP binary files (`features`: those it was built from): one camera,
 * or with a camera per image, camera i + 1 for image i (registered images only).
 */
export declare function toColmapBinary(rec: Reconstruction, features: Features[], 
/** Maps each keypoint (image index, x, y) to the point written, e.g. into undistorted images. */
keypoint?: (image: number, x: number, y: number) => [number, number]): Record<"cameras.bin" | "images.bin" | "points3D.bin", Uint8Array>;
/** A COLMAP binary model as read back (ids as in the files). */
export interface ColmapModel {
    cameras: Map<number, Camera>;
    images: {
        id: number;
        name: string;
        cameraId: number;
        R: Float64Array;
        t: [number, number, number];
        xy: Float64Array;
        point3D: BigInt64Array;
    }[];
    points: {
        id: number;
        xyz: [number, number, number];
        color: [number, number, number];
        error: number;
        track: [number, number][];
    }[];
}
/** Rotation matrix (row-major) of a unit quaternion (w, x, y, z). */
export declare function rotation(w: number, x: number, y: number, z: number): Float64Array;
/** Reads cameras.bin, images.bin and points3D.bin (`colmap ... --output_type BIN`, GLOMAP's sparse/0). */
export declare function readColmapBinary(files: {
    cameras: Uint8Array;
    images: Uint8Array;
    points3D: Uint8Array;
}): ColmapModel;
/**
 * A point's colour as `Reconstruction::ExtractColorsForAllImages` gives it when the mapper has the
 * images (`--image_path`): the mean of the bilinear samples at its observations, rounded; black
 * if none. Without `colorSamples`, the first observation's pixel.
 */
export declare function pointColor(features: Features[], track: [number, number][]): [number, number, number];
/**
 * The reconstruction a COLMAP model describes, in input order (`names`; images it does not hold are
 * unregistered): a camera per image when the model has several, its one camera shared otherwise (so
 * the files written back keep one camera, as COLMAP and GLOMAP write them), tracks as (input index,
 * keypoint index), colours by `pointColor`.
 */
export declare function fromColmapModel(model: ColmapModel, names: string[], features: Features[]): Reconstruction;
