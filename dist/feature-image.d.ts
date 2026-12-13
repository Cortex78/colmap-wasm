/** COLMAP's default SIFT max image size (`FeatureExtractionOptions::EffMaxImageSize`). */
export declare const MAX_IMAGE_SIZE = 3200;
export interface Pixels {
    data: Uint8ClampedArray;
    W: number;
    H: number;
    /** With alpha "mask" on an image with an alpha channel: its alpha, one byte per pixel. */
    alpha?: Uint8Array;
}
/**
 * What feature extraction does with an image's alpha channel. "ignore" (COLMAP): the colours as
 * stored, alpha dropped. "mask": the image composited over black (colours multiplied by alpha), and
 * keypoints dropped where their descriptor reaches a pixel that is not fully opaque.
 */
export type AlphaMode = "ignore" | "mask";
/**
 * Whether the image has an alpha channel: PNG colour types 4 and 6, or RGB / palette with a tRNS
 * chunk; WebP with alpha (VP8X flag or VP8L alpha hint). JPEG never.
 */
export declare function hasAlpha(data: Blob): Promise<boolean>;
/**
 * The image as feature extraction sees it, RGBA with alpha 255, at its own size or reduced to
 * width x height. An image with an alpha channel: its colours as stored ("ignore"), or composited
 * over black with its alpha kept aside at full size for the keypoint mask ("mask").
 */
export declare function pixels(data: Blob, width?: number, height?: number, alpha?: AlphaMode): Promise<Pixels>;
/** The image SIFT sees: reduced to COLMAP's max size when larger, as RGBA and RGB. */
export declare function siftImage(data: Blob, full: Pixels, alpha?: AlphaMode): Promise<Pixels & {
    rgb: Uint8Array;
}>;
/**
 * Per pixel, the distance in pixels to the nearest pixel that is not fully opaque (alpha < 255) or to
 * the outside of the image: a two-pass chamfer transform with steps 1 and sqrt 2 (within 8 %).
 */
export declare function opaqueDistance(alpha: Uint8Array, W: number, H: number): Float32Array;
/**
 * The features of `n` keypoints found on `img` (COLMAP FeatureKeypoint rows and uint8 descriptors):
 * keypoints scaled back to the full image (ScaleKeypoints), masked (MaskFeatures: keypoints on 0
 * pixels dropped; with alpha "mask", those whose descriptor reaches a pixel that is not fully opaque
 * too), with the colour under each and its bilinear samples for the model's points.
 */
export declare function finishFeatures(full: Pixels, img: Pixels, kp: Float32Array, desc: Uint8Array, n: number, maskData: Blob | undefined): Promise<{
    keypoints: Float32Array<ArrayBuffer>;
    descriptors: Uint8Array<ArrayBuffer>;
    colors: Uint8Array<ArrayBuffer>;
    colorSamples: Float32Array<ArrayBuffer>;
    width: number;
    height: number;
    count: number;
}>;
