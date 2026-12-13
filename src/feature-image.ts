// The image side of feature extraction, shared by COLMAP's CPU SIFT (worker-core.ts) and SiftGPU on
// WebGPU (sift-gpu-worker.ts): decoding, COLMAP's reduction to its max image size, and after SIFT
// the keypoints scaled back, masks, and the colours the model files take.

/** COLMAP's default SIFT max image size (`FeatureExtractionOptions::EffMaxImageSize`). */
export const MAX_IMAGE_SIZE = 3200;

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
export async function hasAlpha(data: Blob): Promise<boolean> {
  const b = new Uint8Array(await data.slice(0, 1 << 16).arrayBuffer());
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    const colourType = b[25];
    if (colourType === 4 || colourType === 6) return true;
    if (colourType !== 2 && colourType !== 3) return false;
    for (let o = 8; o + 8 <= b.length;) {
      const len = dv.getUint32(o), type = String.fromCharCode(b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
      if (type === "tRNS") return len > 0;
      if (type === "IDAT" || type === "IEND") return false;
      o += 12 + len;
    }
    return false;
  }
  if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45) {
    const chunk = String.fromCharCode(b[12], b[13], b[14], b[15]);
    if (chunk === "VP8X") return (b[20] & 0x10) !== 0;
    if (chunk === "VP8L") return ((b[24] >> 4) & 1) === 1;
  }
  return false;
}

/**
 * RGBA as stored, the colour channels not multiplied by alpha: COLMAP reads with OpenImageIO's
 * oiio:UnassociatedAlpha and keeps RGB (Bitmap::Read), where a 2D canvas premultiplies. Through
 * WebGL, whose upload can leave alpha unpremultiplied; rows top first.
 */
function straightRgba(bmp: ImageBitmap): Uint8ClampedArray<ArrayBuffer> {
  const W = bmp.width, H = bmp.height;
  const gl = new OffscreenCanvas(W, H).getContext("webgl2", { premultipliedAlpha: false, antialias: false });
  if (!gl) throw new Error("an image has an alpha channel, and reading its colours as COLMAP does needs WebGL 2");
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const out = new Uint8ClampedArray(W * H * 4);
  gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, out);
  gl.deleteFramebuffer(fb);
  gl.deleteTexture(tex);
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return out;
}

/**
 * The image as feature extraction sees it, RGBA with alpha 255, at its own size or reduced to
 * width x height. An image with an alpha channel: its colours as stored ("ignore"), or composited
 * over black with its alpha kept aside at full size for the keypoint mask ("mask").
 */
export async function pixels(data: Blob, width?: number, height?: number, alpha: AlphaMode = "ignore"): Promise<Pixels> {
  let bmp = await createImageBitmap(data, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  if (await hasAlpha(data)) {
    const W0 = bmp.width, H0 = bmp.height, px = straightRgba(bmp);
    bmp.close();
    let a: Uint8Array | undefined;
    if (alpha === "mask") {
      a = new Uint8Array(W0 * H0);
      for (let i = 0; i < a.length; i++) {
        const v = px[4 * i + 3];
        a[i] = v;
        for (let c = 0; c < 3; c++) px[4 * i + c] = Math.round((px[4 * i + c] * v) / 255);
      }
    }
    for (let i = 3; i < px.length; i += 4) px[i] = 255;
    if ((width ?? W0) === W0 && (height ?? H0) === H0) return { data: px, W: W0, H: H0, alpha: a };
    bmp = await createImageBitmap(new ImageData(px, W0, H0));
  }
  const W = width ?? bmp.width, H = height ?? bmp.height;
  const ctx = new OffscreenCanvas(W, H).getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, W, H);
  bmp.close();
  return { data: ctx.getImageData(0, 0, W, H).data, W, H };
}

/** The image SIFT sees: reduced to COLMAP's max size when larger, as RGBA and RGB. */
export async function siftImage(data: Blob, full: Pixels, alpha: AlphaMode = "ignore"): Promise<Pixels & { rgb: Uint8Array }> {
  const { W, H } = full;
  const s = Math.min(1, MAX_IMAGE_SIZE / Math.max(W, H));
  const img = s < 1 ? await pixels(data, Math.round(W * s), Math.round(H * s), alpha) : full;
  const rgb = new Uint8Array(img.W * img.H * 3);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    rgb[i] = img.data[j];
    rgb[i + 1] = img.data[j + 1];
    rgb[i + 2] = img.data[j + 2];
  }
  return { ...img, rgb };
}

/**
 * Per pixel, the distance in pixels to the nearest pixel that is not fully opaque (alpha < 255) or to
 * the outside of the image: a two-pass chamfer transform with steps 1 and sqrt 2 (within 8 %).
 */
export function opaqueDistance(alpha: Uint8Array, W: number, H: number): Float32Array {
  const d = new Float32Array(W * H), D = Math.SQRT2, big = W + H;
  for (let i = 0; i < d.length; i++) d[i] = alpha[i] === 255 ? big : 0;
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : d[y * W + x]);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (d[i] === 0) continue;
      d[i] = Math.min(d[i], at(x - 1, y) + 1, at(x, y - 1) + 1, at(x - 1, y - 1) + D, at(x + 1, y - 1) + D);
    }
  for (let y = H - 1; y >= 0; y--)
    for (let x = W - 1; x >= 0; x--) {
      const i = y * W + x;
      if (d[i] === 0) continue;
      d[i] = Math.min(d[i], at(x + 1, y) + 1, at(x, y + 1) + 1, at(x + 1, y + 1) + D, at(x - 1, y + 1) + D);
    }
  return d;
}

/**
 * The features of `n` keypoints found on `img` (COLMAP FeatureKeypoint rows and uint8 descriptors):
 * keypoints scaled back to the full image (ScaleKeypoints), masked (MaskFeatures: keypoints on 0
 * pixels dropped; with alpha "mask", those whose descriptor reaches a pixel that is not fully opaque
 * too), with the colour under each and its bilinear samples for the model's points.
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
  // Alpha "mask": a keypoint stays only if its descriptor's support (a square of 6 sigma on each side
  // of it, COLMAP's 4 x 4 bins of 3 sigma) lies on fully opaque pixels, so that no descriptor sees the
  // colour under the transparency or the silhouette against it.
  const clear = full.alpha ? opaqueDistance(full.alpha, W, H) : null;
  const keep: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = Math.trunc(kp[6 * i]), y = Math.trunc(kp[6 * i + 1]);
    if (mask && (x < 0 || y < 0 || x >= W || y >= H || mask[(y * W + x) * 4] === 0)) continue;
    if (clear && (x < 0 || y < 0 || x >= W || y >= H || clear[y * W + x] <= 6 * Math.hypot(kp[6 * i + 2], kp[6 * i + 4]))) continue;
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
