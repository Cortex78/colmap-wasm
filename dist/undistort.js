// COLMAP's image undistortion (`colmap image_undistorter`, src/colmap/image/undistortion.cc and
// warp.cc) for the cameras this package makes: the PINHOLE camera UndistortCamera derives (no blank
// pixels: min scale 0.2, max scale 2, no size limit, no ROI), the keypoints moved into it, and the
// image warped by inverse mapping with COLMAP's bilinear interpolation, all in f64 as COLMAP does.
/** Pixel to normalised camera coordinates (CamFromImg); null where COLMAP's Newton iteration fails. */
export function camFromImg(c, x, y) {
    if (c.model === "PINHOLE")
        return [(x - c.cx) / c.focal, (y - c.cy) / (c.focalY ?? c.focal)];
    const u = (x - c.cx) / c.focal, v = (y - c.cy) / c.focal;
    if (c.model === "SIMPLE_PINHOLE" || !c.k)
        return [u, v];
    return iterativeUndistortion(c.k, u, v);
}
/** Normalised camera coordinates (u, v, 1) to pixels (ImgFromCam). */
export function imgFromCam(c, u, v) {
    if (c.model === "PINHOLE")
        return [c.focal * u + c.cx, (c.focalY ?? c.focal) * v + c.cy];
    if (c.model === "SIMPLE_RADIAL" && c.k) {
        const radial = c.k * (u * u + v * v);
        return [c.focal * (u + u * radial) + c.cx, c.focal * (v + v * radial) + c.cy];
    }
    return [c.focal * u + c.cx, c.focal * v + c.cy];
}
/** BasePerspectiveCameraModel::IterativeUndistortion for SIMPLE_RADIAL (Newton, trust region, 100 steps). */
function iterativeUndistortion(k, u0, v0) {
    let x = u0, y = v0;
    for (let i = 0; i < 100; i++) {
        const r2 = x * x + y * y, radial = k * r2;
        const dx = x * radial, dy = y * radial;
        const j00 = k * r2 + 2 * k * x * x + 1, j01 = 2 * k * x * y, j10 = 2 * k * x * y, j11 = k * r2 + 2 * k * y * y + 1;
        const bx = x + dx - u0, by = y + dy - v0;
        // J.partialPivLu().solve(b), 2 x 2.
        let sx, sy;
        if (Math.abs(j10) > Math.abs(j00)) {
            const l = j00 / j10, u11 = j01 - l * j11;
            sy = (bx - l * by) / u11;
            sx = (by - j11 * sy) / j10;
        }
        else {
            const l = j10 / j00, u11 = j11 - l * j01;
            sy = (by - l * bx) / u11;
            sx = (bx - j01 * sy) / j00;
        }
        const radius = Math.max((x * x + y * y) * 0.01, 0.01), n2 = sx * sx + sy * sy;
        if (n2 > radius) {
            const s = Math.sqrt(radius / n2);
            sx *= s;
            sy *= s;
        }
        x -= sx;
        y -= sy;
        if (sx * sx + sy * sy < 1e-10)
            return [x, y];
    }
    return null;
}
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
/** UndistortCamera with COLMAP's default options: the PINHOLE camera of the undistorted image. */
export function undistortCamera(c) {
    const und = { model: "PINHOLE", width: c.width, height: c.height, focal: c.focal, focalY: c.focalY ?? c.focal, cx: c.cx, cy: c.cy };
    if (c.model === "SIMPLE_PINHOLE" || c.model === "PINHOLE")
        return und;
    let leftMin = Infinity, leftMax = -Infinity, rightMin = Infinity, rightMax = -Infinity;
    for (let y = 0; y < c.height; y++) {
        const a = camFromImg(c, 0.5, y + 0.5);
        if (a) {
            const p = imgFromCam(und, a[0], a[1]);
            leftMin = Math.min(leftMin, p[0]);
            leftMax = Math.max(leftMax, p[0]);
        }
        const b = camFromImg(c, c.width - 0.5, y + 0.5);
        if (b) {
            const p = imgFromCam(und, b[0], b[1]);
            rightMin = Math.min(rightMin, p[0]);
            rightMax = Math.max(rightMax, p[0]);
        }
    }
    let topMin = Infinity, topMax = -Infinity, bottomMin = Infinity, bottomMax = -Infinity;
    for (let x = 0; x < c.width; x++) {
        const a = camFromImg(c, x + 0.5, 0.5);
        if (a) {
            const p = imgFromCam(und, a[0], a[1]);
            topMin = Math.min(topMin, p[1]);
            topMax = Math.max(topMax, p[1]);
        }
        const b = camFromImg(c, x + 0.5, c.height - 0.5);
        if (b) {
            const p = imgFromCam(und, b[0], b[1]);
            bottomMin = Math.min(bottomMin, p[1]);
            bottomMax = Math.max(bottomMax, p[1]);
        }
    }
    const cx = und.cx, cy = und.cy;
    // blank_pixels = 0: the scale with no blank pixels.
    const maxScaleX = Math.max(cx / (cx - leftMax), (und.width - 0.5 - cx) / (rightMin - cx));
    const maxScaleY = Math.max(cy / (cy - topMax), (und.height - 0.5 - cy) / (bottomMin - cy));
    const scaleX = clamp(1 / maxScaleX, 0.2, 2), scaleY = clamp(1 / maxScaleY, 0.2, 2);
    const w0 = und.width, h0 = und.height;
    und.width = Math.trunc(Math.max(1, scaleX * w0));
    und.height = Math.trunc(Math.max(1, scaleY * h0));
    und.cx = (cx * und.width) / w0;
    und.cy = (cy * und.height) / h0;
    return und;
}
/** A keypoint of the distorted image in the undistorted one (UndistortReconstruction). */
export function undistortPoint(c, und, x, y) {
    const a = camFromImg(c, x, y);
    return a ? imgFromCam(und, a[0], a[1]) : [x, y];
}
/**
 * WarpImageBetweenCameras from `c` to `und` (bilinear, black outside), RGB or RGBA in, RGBA out; warps at
 * the source size and rescales only if the target is under half of it, which undistortion with
 * these options never asks. Alpha 255 throughout, as COLMAP writes RGB; with `alpha` and an RGBA
 * source, the alpha channel is warped with the colours (pass premultiplied colours) and the pixels
 * outside the source are transparent.
 */
export function undistortImage(src, c, und, { alpha = false } = {}) {
    const W = src.width, H = src.height, out = new Uint8ClampedArray(4 * und.width * und.height), d = src.data, n = src.channels ?? 4;
    const warpAlpha = alpha && n === 4, channels = warpAlpha ? 4 : 3;
    const fx = und.focal, fy = und.focalY ?? und.focal, k = c.model === "SIMPLE_RADIAL" ? c.k ?? 0 : 0;
    for (let y = 0; y < und.height; y++) {
        const v = (y + 0.5 - und.cy) / fy;
        for (let x = 0; x < und.width; x++) {
            const u = (x + 0.5 - und.cx) / fx;
            const radial = k * (u * u + v * v);
            const sx = c.focal * (u + u * radial) + c.cx - 0.5, sy = c.focal * (v + v * radial) + c.cy - 0.5;
            const o = 4 * (y * und.width + x);
            out[o + 3] = warpAlpha ? 0 : 255;
            const x0 = Math.floor(sx), y0 = Math.floor(sy);
            if (x0 < 0 || x0 + 1 >= W || y0 < 0 || y0 + 1 >= H)
                continue;
            const dx = sx - x0, dy = sy - y0, dx1 = 1 - dx, dy1 = 1 - dy;
            const p00 = n * (y0 * W + x0), p01 = p00 + n, p10 = p00 + n * W, p11 = p10 + n;
            for (let ch = 0; ch < channels; ch++) {
                const v0 = dx1 * d[p00 + ch] + dx * d[p01 + ch], v1 = dx1 * d[p10 + ch] + dx * d[p11 + ch];
                out[o + ch] = Math.round(Math.fround(dy1 * v0 + dy * v1));
            }
        }
    }
    return out;
}
//# sourceMappingURL=undistort.js.map