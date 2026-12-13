// The image side of feature extraction, shared by COLMAP's CPU SIFT (worker-core.ts) and SiftGPU on
// WebGPU (sift-gpu-worker.ts): decoding, COLMAP's reduction to its max image size, and after SIFT
// the keypoints scaled back, masks, and the colours the model files take.

/** COLMAP's default SIFT max image size (`FeatureExtractionOptions::EffMaxImageSize`). */
export const MAX_IMAGE_SIZE = 3200;

export interface Pixels { data: Uint8ClampedArray; W: number; H: number }

export async function pixels(data: Blob, width?: number, height?: number): Promise<Pixels> {
  const bmp = await createImageBitmap(data, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const W = width ?? bmp.width, H = height ?? bmp.height;
  const ctx = new OffscreenCanvas(W, H).getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, W, H);
  bmp.close();
  return { data: ctx.getImageData(0, 0, W, H).data, W, H };
}

/** The image SIFT sees: reduced to COLMAP's max size when larger, as RGBA and RGB. */
export async function siftImage(data: Blob, full: Pixels): Promise<Pixels & { rgb: Uint8Array }> {
  const { W, H } = full;
  const s = Math.min(1, MAX_IMAGE_SIZE / Math.max(W, H));
  const img = s < 1 ? await pixels(data, Math.round(W * s), Math.round(H * s)) : full;
  const rgb = new Uint8Array(img.W * img.H * 3);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    rgb[i] = img.data[j];
    rgb[i + 1] = img.data[j + 1];
    rgb[i + 2] = img.data[j + 2];
  }
  return { ...img, rgb };
}

/**
 * The features of `n` keypoints found on `img` (COLMAP FeatureKeypoint rows and uint8 descriptors):
 * keypoints scaled back to the full image (ScaleKeypoints), masked (MaskFeatures: keypoints on 0
 * pixels dropped), with the colour under each and its bilinear samples for the model's points.
 */
export async function finishFeatures(full: Pixels, img: Pixels, kp: Float32Array, desc: Uint8Array, n: number, maskData: Blob | undefined) {
  const { W, H } = full;
  if (img.W !== W || img.H !== H) {
    const sx = W / img.W, sy = H / img.H;
    for (let i = 0; i < n; i++) {
      const k = 6 * i;
      kp[k] *= sx;
      kp[k + 1] *= sy;
      kp[k + 2] *= sx;
      kp[k + 3] *= sy;
      kp[k + 4] *= sx;
      kp[k + 5] *= sy;
    }
  }
  const mask = maskData ? (await pixels(maskData, W, H)).data : null;
  const keep: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = Math.trunc(kp[6 * i]), y = Math.trunc(kp[6 * i + 1]);
    if (mask && (x < 0 || y < 0 || x >= W || y >= H || mask[(y * W + x) * 4] === 0)) continue;
    keep.push(i);
  }
  const out = {
    keypoints: new Float32Array(keep.length * 6),
    descriptors: new Uint8Array(keep.length * 128),
    colors: new Uint8Array(keep.length * 3),
    colorSamples: new Float32Array(keep.length * 3),
  };
  const px = full.data;
  keep.forEach((i, k) => {
    out.keypoints.set(kp.subarray(6 * i, 6 * i + 6), 6 * k);
    out.descriptors.set(desc.subarray(128 * i, 128 * i + 128), 128 * k);
    const x = Math.min(W - 1, Math.max(0, Math.floor(kp[6 * i]))), y = Math.min(H - 1, Math.max(0, Math.floor(kp[6 * i + 1])));
    const p = (y * W + x) * 4;
    out.colors.set([px[p], px[p + 1], px[p + 2]], 3 * k);
    // As Reconstruction::ExtractColorsForAllImages samples it (Bitmap::InterpolateBilinear at
    // (x - 0.5, y - 0.5), FreeImage's bottom-up rows: valid for 0 <= x' < W - 1, 0 < y' <= H - 1).
    const xs = kp[6 * i] - 0.5, ys = kp[6 * i + 1] - 0.5;
    const iy = H - 1 - ys, x0 = Math.floor(xs), b0 = Math.floor(iy);
    if (x0 < 0 || x0 + 1 >= W || b0 < 0 || b0 + 1 >= H) {
      out.colorSamples.fill(NaN, 3 * k, 3 * k + 3);
      return;
    }
    const dx = xs - x0, dy = iy - b0, r0 = H - 1 - b0, r1 = r0 - 1;  // bottom-up rows b0, b0 + 1
    for (let c = 0; c < 3; c++) {
      const v0 = (1 - dx) * px[(r0 * W + x0) * 4 + c] + dx * px[(r0 * W + x0 + 1) * 4 + c];
      const v1 = (1 - dx) * px[(r1 * W + x0) * 4 + c] + dx * px[(r1 * W + x0 + 1) * 4 + c];
      out.colorSamples[3 * k + c] = Math.fround((1 - dy) * v0 + dy * v1);
    }
  });
  return { width: W, height: H, count: keep.length, ...out };
}
