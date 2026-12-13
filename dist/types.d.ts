/** An input image: a `File` (its name is used) or any `Blob` with a name. */
export type ImageInput = File | {
    name: string;
    data: Blob;
};
/** COLMAP SIFT features of one image. */
export interface Features {
    width: number;
    height: number;
    count: number;
    /** count × 6: x, y (pixels, COLMAP convention: pixel centres at +0.5) and the affine shape a11, a12, a21, a22. */
    keypoints: Float32Array;
    /** count × 128: COLMAP's uint8 SIFT descriptors. */
    descriptors: Uint8Array;
    /** count × 3: RGB at each keypoint (the pixel it falls in). */
    colors: Uint8Array;
    /**
     * count × 3: RGB at each keypoint as COLMAP samples it for point colours (bilinear at
     * (x − 0.5, y − 0.5), unrounded; NaN where COLMAP's sampler declines). See `pointColor`.
     */
    colorSamples?: Float32Array;
}
/** Raw (unverified) matches between images `a` and `b`. */
export interface PairMatches {
    a: number;
    b: number;
    /** Keypoint indices in A and B. */
    ia: Uint32Array;
    ib: Uint32Array;
}
/**
 * A camera: SIMPLE_PINHOLE (k = 0), SIMPLE_RADIAL (x = f u (1 + k (u^2 + v^2)) + cx, as COLMAP), or
 * PINHOLE (focal along x, `focalY` along y; what undistortion produces).
 */
export interface Camera {
    model: "SIMPLE_PINHOLE" | "SIMPLE_RADIAL" | "PINHOLE";
    width: number;
    height: number;
    focal: number;
    cx: number;
    cy: number;
    k?: number;
    focalY?: number;
}
export interface ImagePose {
    name: string;
    registered: boolean;
    /** World → camera rotation, row-major (null if not registered). */
    R: Float64Array | null;
    /** World → camera translation (null if not registered). */
    t: [number, number, number] | null;
    /** This image's own camera, when each image has one (`cameraModel` "simple_radial_per_image" or "simple_pinhole_per_image"). */
    camera?: Camera;
}
export interface Point3D {
    xyz: [number, number, number];
    color: [number, number, number];
    /** Mean reprojection error (pixels). */
    error: number;
    /** Observations: [image index, keypoint index]. */
    track: [number, number][];
}
export interface Reconstruction {
    /** The shared camera, or with a camera per image, the first registered image's. */
    camera: Camera;
    images: ImagePose[];
    points: Point3D[];
}
export type Stage = "features" | "matching" | "mapping";
export interface Progress {
    stage: Stage;
    done: number;
    total: number;
}
