/**
 * SIFT on WebGPU: SiftGPU's CUDA path (ProgramCU.cu, PyramidCU.cpp, SiftGPU 4.0 as COLMAP 4.2.1 ships
 * it), the code behind `colmap feature_extractor` with `--FeatureExtraction.use_gpu 1`, in WGSL.
 *
 * Steps as SiftGPU takes them, with the arguments COLMAP passes (`-fo -1 -d 3 -t 0.00667 -e 10
 * -tc2 8192 -mo 2 -maxd 6400`):
 * - input: the grey image (COLMAP's Bitmap::CloneAsGrey) as floats / 255, its width truncated to a
 *   multiple of 4 (GLTexInput::TruncateWidthCU drops the last columns);
 * - octave -1: UpsampleKernel<1> (rows and columns linearly interpolated, index fetches past the
 *   data read 0), then the initial smoothing; later octaves sample every second pixel of the
 *   previous octave's level 3 (DownsampleKernel), each octave stored at its width rounded up to 4;
 * - six Gaussian levels per octave by separable filters (CreateFilterKernel: half width
 *   ceil(4 sigma - 0.5), 5 to 33 taps, clamped at the row and column ends), five differences and
 *   the gradients (magnitude / 2, atan2) of levels 1 to 3;
 * - extrema of the differences 2 to 4 (ComputeKEY_Kernel: |v| > 0.8 t, the same-row test first,
 *   the edge test with (e + 1)^2 / e, one Newton step for the sub-pixel and sub-scale offset,
 *   |offset| < 1 and the interpolated value above t), listed per level in row order;
 * - the coarsest levels kept first up to 8,192 keypoints (-tc2, TruncateMethod 1);
 * - orientations (ComputeOrientation_Kernel: 36 bins over a 3 sigma window weighted by a 1.5 sigma
 *   Gaussian, six [1 1 1] / 3 smoothings, peaks above 0.8 of the highest, up to two, kept as 16-bit
 *   fractions of a turn), each orientation its own feature (ReshapeFeatureListCPU);
 * - descriptors (ComputeDescriptor_Kernel: 4 x 4 cells of 3 sigma, 8 bins, bilinear in position
 *   and orientation, Gaussian of 2 cells), normalised, clipped at 0.2 and normalised again;
 * - keypoints back in image pixels (DownloadKeypoints: the orientation mirrored), descriptors as
 *   COLMAP stores them (L1-root normalised, x 512, rounded, at most 255).
 * The order of the features is SiftGPU's: octaves from the finest, levels ascending, keypoints in
 * row order, two orientations of one keypoint adjacent.
 */
/** COLMAP's SiftExtractionOptions defaults as they reach SiftGPU. */
export interface SiftGpuOptions {
    firstOctave?: number;
    octaveResolution?: number;
    peakThreshold?: number;
    edgeThreshold?: number;
    maxNumFeatures?: number;
    maxNumOrientations?: number;
}
export interface SiftGpuResult {
    /** COLMAP FeatureKeypoint rows: x, y, a11, a12, a21, a22. */
    keypoints: Float32Array;
    descriptors: Uint8Array;
    count: number;
    /** Keypoints detected per level (octaves from the finest, 3 levels each), before the feature cap. */
    detected?: number[];
}
/** CreateFilterKernel. */
export declare function filterKernel(sigma: number): Float32Array;
export declare class SiftGpu {
    readonly device: GPUDevice;
    private pipes;
    private layouts;
    private uniform;
    private cap;
    private bufs;
    private octaves;
    private listCap;
    private count;
    private list;
    private keys;
    private orient;
    private feats;
    private des;
    private featCap;
    private own;
    private constructor();
    static create(device?: GPUDevice): Promise<SiftGpu>;
    destroy(): void;
    private releaseImage;
    private storage;
    private ensureFeatures;
    private read;
    /** SIFT of a grey image (row-major bytes, `width` x `height`), as COLMAP's SiftGPU extractor returns it. */
    extract(grey: Uint8Array, width: number, height: number, options?: SiftGpuOptions): Promise<SiftGpuResult>;
    /** Linear dispatches beyond 65,535 workgroups go over a second dimension (the shaders index g.x + g.y nw.x WG). */
    private dispatch;
}
/** COLMAP's Bitmap::CloneAsGrey on RGBA pixels: .2126 R + .7152 G + .0722 B + .5 in single precision, truncated. */
export declare function greyFromRgba(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array;
