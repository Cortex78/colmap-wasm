import type { Camera } from "./types.ts";
/** Pixel to normalised camera coordinates (CamFromImg); null where COLMAP's Newton iteration fails. */
export declare function camFromImg(c: Camera, x: number, y: number): [number, number] | null;
/** Normalised camera coordinates (u, v, 1) to pixels (ImgFromCam). */
export declare function imgFromCam(c: Camera, u: number, v: number): [number, number];
/** UndistortCamera with COLMAP's default options: the PINHOLE camera of the undistorted image. */
export declare function undistortCamera(c: Camera): Camera;
/** A keypoint of the distorted image in the undistorted one (UndistortReconstruction). */
export declare function undistortPoint(c: Camera, und: Camera, x: number, y: number): [number, number];
/**
 * WarpImageBetweenCameras from `c` to `und` (bilinear, black outside), RGB or RGBA in, RGBA out; warps at
 * the source size and rescales only if the target is under half of it, which undistortion with
 * these options never asks. Alpha 255 throughout, as COLMAP writes RGB; with `alpha` and an RGBA
 * source, the alpha channel is warped with the colours (pass premultiplied colours) and the pixels
 * outside the source are transparent.
 */
export declare function undistortImage(src: {
    data: Uint8ClampedArray | Uint8Array;
    width: number;
    height: number;
    channels?: 3 | 4;
}, c: Camera, und: Camera, { alpha }?: {
    alpha?: boolean;
}): Uint8ClampedArray;
