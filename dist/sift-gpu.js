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
const WG = 64;
const SLOT = 256;
const KERNEL_MAX_WIDTH = 33, KERNEL_MIN_WIDTH = 5;
const COMMON = /* wgsl */ `
struct P {
  w: u32, h: u32, sw: u32, sh: u32,
  fw: u32, lvl: u32, n: u32, flag: u32,
  t0: f32, t1: f32, te: f32, sigma: f32,
  step: f32, gf: f32, sf: f32, wf: f32,
  k: array<vec4<f32>, 9>,
}
@group(0) @binding(0) var<uniform> p: P;
fn tap(i: u32) -> f32 { return p.k[i >> 2u][i & 3u]; }
`;
const UPSAMPLE = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
fn f(i: i32) -> f32 { if (i < 0 || i >= i32(p.sw * p.sh)) { return 0.0; } return src[i]; }
// UpsampleKernel<1>: one source column of one destination row, two destination pixels.
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  let col = g.x % p.sw; let drow = g.x / p.sw;
  if (drow >= p.sh * 2u) { return; }
  var index = i32((drow >> 1u) * p.sw + col);
  let di = (p.sw * drow + col) * 2u;
  if ((drow & 1u) != 0u) {
    let v11 = f(index); let v12 = f(index + 1);
    index += i32(p.sw);
    let v21 = f(index); let v22 = f(index + 1);
    let w1 = 0.5; let w2 = 1.0 - w1;
    let v1 = v21 * w1 + w2 * v11; let v2 = v22 * w1 + w2 * v12;
    dst[di] = v1; dst[di + 1u] = v1 * 0.5 + v2 * 0.5;
  } else {
    let v1 = f(index); let v2 = f(index + 1);
    dst[di] = v1; dst[di + 1u] = v1 * 0.5 + v2 * 0.5;
  }
}`;
const DOWNSAMPLE = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  if (g.x >= p.w * p.h) { return; }
  let x = g.x % p.w; let y = g.x / p.w;
  dst[g.x] = src[(y << 1u) * p.sw + min(x << 1u, p.sw - 1u)];
}`;
const FILTER_H = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  if (g.x >= p.w * p.h) { return; }
  let x = i32(g.x % p.w); let y = i32(g.x / p.w);
  let lo = y * i32(p.w); let hi = lo + i32(p.w) - 1; let half = i32(p.fw >> 1u);
  var v = 0.0;
  for (var i = 0u; i < p.fw; i++) { v += src[clamp(lo + x - half + i32(i), lo, hi)] * tap(i); }
  dst[g.x] = v;
}`;
const FILTER_V = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  if (g.x >= p.w * p.h) { return; }
  let x = g.x % p.w; let y = i32(g.x / p.w); let half = i32(p.fw >> 1u);
  var v = 0.0;
  for (var i = 0u; i < p.fw; i++) { v += src[u32(clamp(y - half + i32(i), 0, i32(p.h) - 1)) * p.w + x] * tap(i); }
  dst[g.x] = v;
}`;
// ComputeDOG_Kernel; flag 1: the gradient too.
const DOG = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> cur: array<f32>;
@group(0) @binding(2) var<storage, read> prev: array<f32>;
@group(0) @binding(3) var<storage, read_write> dog: array<f32>;
@group(0) @binding(4) var<storage, read_write> got: array<vec2<f32>>;
fn f(i: i32) -> f32 { if (i < 0 || i >= i32(p.w * p.h)) { return 0.0; } return cur[i]; }
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  if (g.x >= p.w * p.h) { return; }
  let i = i32(g.x);
  dog[g.x] = cur[g.x] - prev[g.x];
  if (p.flag == 1u) {
    let dx = f(i + 1) - f(i - 1); let dy = f(i + i32(p.w)) - f(i - i32(p.w));
    let grd = 0.5 * sqrt(dx * dx + dy * dy);
    var rot = 0.0; if (grd != 0.0) { rot = atan2(dy, dx); }
    got[g.x] = vec2<f32>(grd, rot);
  }
}`;
// ComputeKEY_Kernel; detected keypoints appended to the list: col, row, dx, dy, ds, sign, level.
const KEY = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> dp: array<f32>;
@group(0) @binding(2) var<storage, read> dc: array<f32>;
@group(0) @binding(3) var<storage, read> dn: array<f32>;
@group(0) @binding(4) var<storage, read_write> count: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> list: array<vec4<f32>>;
var<private> v: f32; var<private> nmax: f32; var<private> nmin: f32;
// READ_CMP_DOG_DATA: false when the extremum test fails.
fn cmp(a: f32, b: f32, c: f32) -> bool {
  if (v > nmax) {
    nmax = max(nmax, a); nmax = max(nmax, b); nmax = max(nmax, c);
    if (v < nmax) { return false; }
  } else {
    nmin = min(nmin, a); nmin = min(nmin, b); nmin = min(nmin, c);
    if (v > nmin) { return false; }
  }
  return true;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let col = g.x; let row = g.y; let w = p.w;
  if (!(row > 0u && col > 0u && row < p.h - 1u && col < w - 1u)) { return; }
  let i0 = (row - 1u) * w + col; let i1 = row * w + col; let i2 = (row + 1u) * w + col;
  v = dc[i1];
  if (abs(v) <= p.t0) { return; }
  let d10 = dc[i1 - 1u]; let d12 = dc[i1 + 1u];
  nmax = max(d10, d12); nmin = min(d10, d12);
  if (v <= nmax && v >= nmin) { return; }
  let d00 = dc[i0 - 1u]; let d01 = dc[i0]; let d02 = dc[i0 + 1u];
  if (!cmp(d00, d01, d02)) { return; }
  let d20 = dc[i2 - 1u]; let d21 = dc[i2]; let d22 = dc[i2 + 1u];
  if (!cmp(d20, d21, d22)) { return; }
  let vx2 = v * 2.0;
  let fxx = d10 + d12 - vx2; let fyy = d01 + d21 - vx2;
  let fxy = 0.25 * (d22 + d00 - d20 - d02);
  let temp1 = fxx * fyy - fxy * fxy; let temp2 = (fxx + fyy) * (fxx + fyy);
  if (temp1 <= 0.0 || temp2 > p.te * temp1) { return; }
  let p00 = dp[i0 - 1u]; let p01 = dp[i0]; let p02 = dp[i0 + 1u];
  if (!cmp(p00, p01, p02)) { return; }
  let p10 = dp[i1 - 1u]; let p11 = dp[i1]; let p12 = dp[i1 + 1u];
  if (!cmp(p10, p11, p12)) { return; }
  let p20 = dp[i2 - 1u]; let p21 = dp[i2]; let p22 = dp[i2 + 1u];
  if (!cmp(p20, p21, p22)) { return; }
  let n00 = dn[i0 - 1u]; let n01 = dn[i0]; let n02 = dn[i0 + 1u];
  if (!cmp(n00, n01, n02)) { return; }
  let n10 = dn[i1 - 1u]; let n11 = dn[i1]; let n12 = dn[i1 + 1u];
  if (!cmp(n10, n11, n12)) { return; }
  let n20 = dn[i2 - 1u]; let n21 = dn[i2]; let n22 = dn[i2 + 1u];
  if (!cmp(n20, n21, n22)) { return; }
  var dx = 0.0; var dy = 0.0; var ds = 0.0; var passed = true;
  let fx = 0.5 * (d12 - d10); let fy = 0.5 * (d21 - d01); let fs = 0.5 * (n11 - p11);
  let fss = n11 + p11 - vx2;
  let fxs = 0.25 * (n12 + p10 - n10 - p12);
  let fys = 0.25 * (n21 + p01 - n01 - p21);
  var A0 = select(vec4<f32>(-fxx, -fxy, -fxs, fx), vec4<f32>(fxx, fxy, fxs, -fx), fxx > 0.0);
  var A1 = select(vec4<f32>(-fxy, -fyy, -fys, fy), vec4<f32>(fxy, fyy, fys, -fy), fxy > 0.0);
  var A2 = select(vec4<f32>(-fxs, -fys, -fss, fs), vec4<f32>(fxs, fys, fss, -fs), fxs > 0.0);
  let maxa = max(max(A0.x, A1.x), A2.x);
  if (maxa >= 1e-10) {
    if (maxa == A1.x) { let t = A1; A1 = A0; A0 = t; } else if (maxa == A2.x) { let t = A2; A2 = A0; A0 = t; }
    A0.y /= A0.x; A0.z /= A0.x; A0.w /= A0.x;
    A1.y -= A1.x * A0.y; A1.z -= A1.x * A0.z; A1.w -= A1.x * A0.w;
    A2.y -= A2.x * A0.y; A2.z -= A2.x * A0.z; A2.w -= A2.x * A0.w;
    if (abs(A2.y) > abs(A1.y)) { let t = A2; A2 = A1; A1 = t; }
    if (abs(A1.y) >= 1e-10) {
      A1.z /= A1.y; A1.w /= A1.y;
      A2.z -= A2.y * A1.z; A2.w -= A2.y * A1.w;
      if (abs(A2.z) >= 1e-10) {
        ds = A2.w / A2.z;
        dy = A1.w - ds * A1.z;
        dx = A0.w - ds * A0.z - dy * A0.y;
        passed = abs(v + 0.5 * (dx * fx + dy * fy + ds * fs)) > p.t1 && abs(ds) < 1.0 && abs(dx) < 1.0 && abs(dy) < 1.0;
      }
    }
  }
  if (!passed) { return; }
  let slot = atomicAdd(&count, 1u);
  if (slot >= p.n) { return; }
  list[2u * slot] = vec4<f32>(f32(col), f32(row), dx, dy);
  list[2u * slot + 1u] = vec4<f32>(ds, select(-1.0, 1.0, v > nmax), f32(p.lvl), 0.0);
}`;
// ComputeOrientation_Kernel (several orientations): two 16-bit fractions of a turn packed in a u32.
const ORIENT = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> got: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<u32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  let idx = g.x;
  if (idx >= p.n) { return; }
  let key = keys[p.lvl + idx];
  let ten_degree_per_radius = 5.7295779513082320876798154814105;
  var vote: array<f32, 37>;
  let gsigma = key.z * p.gf; let win = abs(key.z) * p.sf;
  let dist_threshold = win * win + 0.5;
  let factor = -0.5 / (gsigma * gsigma);
  let xmin = max(1.5, floor(key.x - win) + 0.5); let ymin = max(1.5, floor(key.y - win) + 0.5);
  let xmax = min(f32(p.w) - 1.5, floor(key.x + win) + 0.5); let ymax = min(f32(p.h) - 1.5, floor(key.y + win) + 0.5);
  for (var i = 0; i < 37; i++) { vote[i] = 0.0; }
  for (var y = ymin; y <= ymax; y += 1.0) {
    for (var x = xmin; x <= xmax; x += 1.0) {
      let dx = x - key.x; let dy = y - key.y;
      let sq = dx * dx + dy * dy;
      if (sq >= dist_threshold) { continue; }
      let gv = got[u32(y) * p.w + u32(x)];
      let weight = gv.x * exp(sq * factor);
      var oidx = i32(floor(gv.y * ten_degree_per_radius));
      if (oidx < 0) { oidx += 36; }
      vote[oidx] += weight;
    }
  }
  let one_third = 1.0 / 3.0;
  for (var i = 0; i < 6; i++) {
    vote[36] = vote[0];
    var pre = vote[35];
    for (var j = 0; j < 36; j++) {
      let t = one_third * (pre + vote[j] + vote[j + 1]);
      pre = vote[j]; vote[j] = t;
    }
  }
  vote[36] = vote[0];
  var max_vote = vote[0];
  for (var i = 1; i < 36; i++) { max_vote = max(max_vote, vote[i]); }
  let vote_threshold = max_vote * 0.8;
  var pre = vote[35];
  var max_rot = vec2<f32>(0.0, 0.0); var max_vot = vec2<f32>(0.0, 0.0);
  var ocount = 0;
  for (var i = 0; i < 36; i++) {
    let next = vote[i + 1];
    if (vote[i] > vote_threshold && vote[i] > pre && vote[i] > next) {
      let di = 0.5 * (next - pre) / (vote[i] + vote[i] - next - pre);
      let rot = f32(i) + di + 0.5;
      let weight = vote[i];
      if (weight > max_vot.y) {
        if (weight > max_vot.x) {
          max_vot.y = max_vot.x; max_rot.y = max_rot.x; max_vot.x = weight; max_rot.x = rot;
        } else { max_vot.y = weight; max_rot.y = rot; }
        ocount++;
      }
    }
    pre = vote[i];
  }
  var fr1 = max_rot.x / 36.0; if (fr1 < 0.0) { fr1 += 1.0; }
  var us1 = 65535u; if (ocount != 0) { us1 = u32(floor(fr1 * 65535.0)) & 0xffffu; }
  var us2 = 65535u;
  if (ocount > 1) { var fr2 = max_rot.y / 36.0; if (fr2 < 0.0) { fr2 += 1.0; } us2 = u32(floor(fr2 * 65535.0)) & 0xffffu; }
  outp[p.lvl + idx] = (us2 << 16u) | us1;
}`;
// ComputeDescriptor_Kernel: one thread per cell, 8 bins out.
const DESC = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> got: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> feats: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> des: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  let idx = g.x; let fidx = idx >> 4u;
  if (fidx >= p.n) { return; }
  let PI = 3.14159265358979323846;
  let rpi = 4.0 / PI;
  let key = feats[p.lvl + fidx];
  let bidx = idx & 15u; let ix = f32(bidx & 3u); let iy = f32(bidx >> 2u);
  let spt = abs(key.z * p.wf);
  let s = sin(key.w); let c = cos(key.w);
  var anglef = key.w; if (key.w > PI) { anglef = key.w - 2.0 * PI; }
  let cspt = c * spt; let sspt = s * spt; let crspt = c / spt; let srspt = s / spt;
  let ox = ix - 1.5; let oy = iy - 1.5;
  let ptx = cspt * ox - sspt * oy + key.x; let pty = cspt * oy + sspt * ox + key.y;
  let bsz = abs(cspt) + abs(sspt);
  let xmin = max(1.5, floor(ptx - bsz) + 0.5); let ymin = max(1.5, floor(pty - bsz) + 0.5);
  let xmax = min(f32(p.w) - 1.5, floor(ptx + bsz) + 0.5); let ymax = min(f32(p.h) - 1.5, floor(pty + bsz) + 0.5);
  var d: array<f32, 9>;
  for (var i = 0; i < 9; i++) { d[i] = 0.0; }
  for (var y = ymin; y <= ymax; y += 1.0) {
    for (var x = xmin; x <= xmax; x += 1.0) {
      let dx = x - ptx; let dy = y - pty;
      let nx = crspt * dx + srspt * dy; let ny = crspt * dy - srspt * dx;
      let nxn = abs(nx); let nyn = abs(ny);
      if (nxn < 1.0 && nyn < 1.0) {
        let cc = got[u32(y) * p.w + u32(x)];
        let dnx = nx + ox; let dny = ny + oy;
        let ww = exp(-0.125 * (dnx * dnx + dny * dny));
        let weight = ww * (1.0 - nxn) * (1.0 - nyn) * cc.x;
        var theta = (anglef - cc.y) * rpi;
        if (theta < 0.0) { theta += 8.0; }
        let fo = floor(theta); let fi = i32(fo);
        d[fi] += (fo + 1.0 - theta) * weight;
        d[fi + 1] += (theta - fo) * weight;
      }
    }
  }
  d[0] += d[8];
  let o = (p.lvl + fidx) * 128u + bidx * 8u;
  for (var i = 0u; i < 8u; i++) { des[o + i] = d[i]; }
}`;
// NormalizeDescriptor_Kernel.
const NORMALIZE = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> des: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = vec3<u32>(gid.x + gid.y * nw.x * ${WG}u, 0u, 0u);
  if (g.x >= p.n) { return; }
  let s = g.x * 128u;
  var n1 = 0.0;
  for (var i = 0u; i < 128u; i++) { n1 += des[s + i] * des[s + i]; }
  n1 = inverseSqrt(n1);
  var n2 = 0.0;
  for (var i = 0u; i < 128u; i++) { let t = min(0.2, des[s + i] * n1); des[s + i] = t; n2 += t * t; }
  n2 = inverseSqrt(n2);
  for (var i = 0u; i < 128u; i++) { des[s + i] *= n2; }
}`;
/** CreateFilterKernel. */
export function filterKernel(sigma) {
    let sz = Math.ceil(Math.fround(Math.fround(4 * sigma) - 0.5));
    let width = 2 * sz + 1;
    if (width > KERNEL_MAX_WIDTH) {
        sz = KERNEL_MAX_WIDTH >> 1;
        width = KERNEL_MAX_WIDTH;
    }
    else if (width < KERNEL_MIN_WIDTH) {
        sz = KERNEL_MIN_WIDTH >> 1;
        width = KERNEL_MIN_WIDTH;
    }
    const k = new Float32Array(width);
    const rv = Math.fround(1 / Math.fround(sigma * sigma));
    let ksum = 0;
    for (let i = -sz; i <= sz; ++i) {
        const v = Math.fround(Math.exp(Math.fround(Math.fround(-0.5 * i * i) * rv)));
        k[i + sz] = v;
        ksum = Math.fround(ksum + v);
    }
    const inv = Math.fround(1 / ksum);
    for (let i = 0; i < width; i++)
        k[i] = Math.fround(k[i] * inv);
    return k;
}
/** SiftParam for octave_resolution levels (level_min -1). */
function params(d, firstOctave) {
    const levelMin = -1, levelMax = d + 1;
    const sigmak = Math.fround(Math.pow(2, 1 / d));
    const sigma0 = Math.fround(1.6 * Math.pow(2, 1 / d));
    const sigman = 0.5;
    const dsigma0 = Math.fround(sigma0 * Math.sqrt(1 - 1 / (sigmak * sigmak)));
    const sigmas = [];
    for (let i = levelMin + 1; i <= levelMax; i++)
        sigmas.push(Math.fround(dsigma0 * Math.pow(sigmak, i)));
    const sa = Math.fround(sigma0 * Math.pow(2, levelMin / d)), sb = Math.fround(sigman / Math.pow(2, firstOctave));
    const initial = sa > sb + 0.001 ? Math.fround(Math.sqrt(sa * sa - sb * sb)) : 0;
    const levelSigma = (lev) => Math.fround(sigma0 * Math.pow(2, lev / d));
    return { levelMin, levelMax, levels: levelMax - levelMin + 1, sigmak, sigma0, sigmas, initial, levelSigma, levelDs: Math.min(levelMin + d, levelMax) };
}
export class SiftGpu {
    device;
    pipes = {};
    layouts = {};
    uniform = null;
    cap = 0;
    bufs = null;
    octaves = [];
    listCap = 1 << 16;
    count;
    list;
    keys = null;
    orient = null;
    feats = null;
    des = null;
    featCap = 0;
    own;
    constructor(device, own) {
        this.device = device;
        this.own = own;
        const storage = (n, extra = 0) => device.createBuffer({ size: n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra });
        this.count = storage(16);
        this.list = storage(this.listCap * 32);
        const defs = [
            ["up", UPSAMPLE, ["r", "w"]],
            ["down", DOWNSAMPLE, ["r", "w"]],
            ["fh", FILTER_H, ["r", "w"]],
            ["fv", FILTER_V, ["r", "w"]],
            ["dog", DOG, ["r", "r", "w", "w"]],
            ["key", KEY, ["r", "r", "r", "w", "w"]],
            ["ori", ORIENT, ["r", "r", "w"]],
            ["des", DESC, ["r", "r", "w"]],
            ["norm", NORMALIZE, ["w"]],
        ];
        for (const [name, code, kinds] of defs) {
            const layout = device.createBindGroupLayout({
                entries: [
                    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
                    ...kinds.map((k, i) => ({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: (k === "r" ? "read-only-storage" : "storage") } })),
                ],
            });
            this.layouts[name] = layout;
            this.pipes[name] = device.createComputePipeline({
                layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
                compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
            });
        }
    }
    static async create(device) {
        let own = false;
        if (!device) {
            const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
            if (!adapter)
                throw new Error("WebGPU is not available");
            device = await adapter.requestDevice({
                requiredLimits: {
                    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30),
                    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30),
                    maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 8),
                },
            });
            own = true;
        }
        return new SiftGpu(device, own);
    }
    destroy() {
        for (const b of [this.uniform, this.count, this.list, this.keys, this.orient, this.feats, this.des])
            b?.destroy();
        this.releaseImage();
        if (this.own)
            this.device.destroy();
    }
    releaseImage() {
        if (this.bufs) {
            [this.bufs.input, this.bufs.tmp, ...this.bufs.gauss, ...this.bufs.dog].forEach((b) => b.destroy());
            this.bufs = null;
        }
        this.octaves.forEach((o) => o.got.forEach((b) => b.destroy()));
        this.octaves = [];
        this.cap = 0;
    }
    storage(bytes) {
        return this.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    }
    ensureFeatures(n) {
        if (n <= this.featCap)
            return;
        this.featCap = Math.max(1024, 1 << Math.ceil(Math.log2(n)));
        for (const b of [this.keys, this.orient, this.feats, this.des])
            b?.destroy();
        this.keys = this.storage(this.featCap * 16);
        this.orient = this.storage(this.featCap * 4);
        this.feats = this.storage(this.featCap * 16);
        this.des = this.storage(this.featCap * 512);
    }
    async read(buf, bytes) {
        const size = Math.ceil(bytes / 4) * 4;
        const staging = this.device.createBuffer({ size: Math.max(16, size), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(buf, 0, staging, 0, size);
        this.device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const out = staging.getMappedRange().slice(0, bytes);
        staging.destroy();
        return out;
    }
    /** SIFT of a grey image (row-major bytes, `width` x `height`), as COLMAP's SiftGPU extractor returns it. */
    async extract(grey, width, height, options = {}) {
        const d = options.octaveResolution ?? 3;
        const firstOctave = Math.max(-1, Math.min(0, options.firstOctave ?? -1));
        const peak = options.peakThreshold ?? 0.02 / d;
        const edge = options.edgeThreshold ?? 10;
        const maxFeatures = options.maxNumFeatures ?? 8192;
        const sp = params(d, firstOctave);
        const dev = this.device;
        // The input as SiftGPU's CUDA path receives it: floats / 255, width truncated to a multiple of 4.
        const W = width & ~3, H = height;
        if (W < 16 || H < 16)
            return { keypoints: new Float32Array(0), descriptors: new Uint8Array(0), count: 0 };
        const input = new Float32Array(W * H);
        for (let y = 0; y < H; y++)
            for (let x = 0; x < W; x++)
                input[y * W + x] = Math.fround(grey[y * width + x] / 255);
        // Octave sizes (ResizePyramid: the first octave's size halved per octave, stored at widths rounded up to 4).
        const w0 = firstOctave < 0 ? W << 1 : W, h0 = firstOctave < 0 ? H << 1 : H;
        const noct = Math.max(1, Math.floor(Math.log2(Math.min(w0, h0))) - 3);
        const sizes = [];
        for (let i = 0, w = w0, h = h0; i < noct; i++, w >>= 1, h >>= 1)
            sizes.push({ w: ((w + 3) >> 2) << 2, h });
        const px0 = sizes[0].w * sizes[0].h;
        const key = `${W}x${H}:${firstOctave}`;
        if (this.cap !== px0 || this.octaves.length !== noct || this.octaves[0]?.w !== sizes[0].w || this._key !== key) {
            this.releaseImage();
            this.bufs = {
                input: this.storage(W * H * 4),
                tmp: this.storage(px0 * 4),
                gauss: Array.from({ length: sp.levels }, () => this.storage(px0 * 4)),
                dog: Array.from({ length: sp.levels }, () => this.storage(px0 * 4)),
            };
            this.octaves = sizes.map((s, i) => ({ o: firstOctave + i, w: s.w, h: s.h, got: Array.from({ length: d }, () => this.storage(s.w * s.h * 8)) }));
            this.cap = px0;
            this._key = key;
        }
        const B = this.bufs;
        dev.queue.writeBuffer(B.input, 0, input);
        // Uniform slots for every pass of the pyramid and detection.
        const slots = [];
        const slot = (f) => {
            const ab = new ArrayBuffer(SLOT);
            f(new Uint32Array(ab), new Float32Array(ab));
            slots.push(ab);
            return (slots.length - 1) * SLOT;
        };
        const filterSlot = (w, h, sigma) => slot((u, f) => {
            const k = filterKernel(sigma);
            u[0] = w;
            u[1] = h;
            u[4] = k.length;
            f.set(k, 16);
        });
        const passes = [];
        const dispatch1 = (n) => n;
        const t0 = Math.fround(0.8 * peak), te = Math.fround(((edge + 1) * (edge + 1)) / edge);
        for (let i = 0; i < noct; i++) {
            const { w, h } = sizes[i];
            const g = B.gauss;
            if (i === 0) {
                if (firstOctave < 0) {
                    passes.push({ pipe: "up", off: slot((u) => { u[0] = W * 2; u[1] = H * 2; u[2] = W; u[3] = H; }), bufs: [B.input, g[0]], n: dispatch1(W * H * 2) });
                    const fs = filterSlot(w, h, sp.initial);
                    passes.push({ pipe: "fh", off: fs, bufs: [g[0], B.tmp], n: w * h }, { pipe: "fv", off: fs, bufs: [B.tmp, g[0]], n: w * h });
                }
                else {
                    const fs = filterSlot(w, h, sp.initial);
                    passes.push({ pipe: "fh", off: fs, bufs: [B.input, B.tmp], n: w * h }, { pipe: "fv", off: fs, bufs: [B.tmp, g[0]], n: w * h });
                }
            }
            else {
                // The previous octave's level level_ds (index 3), every second pixel.
                const prev = sizes[i - 1];
                passes.push({ pipe: "down", off: slot((u) => { u[0] = w; u[1] = h; u[2] = prev.w; u[3] = prev.h; }), bufs: [g[sp.levelDs - sp.levelMin], g[0]], n: w * h });
            }
            for (let k = 0; k < sp.levels - 1; k++) {
                const fs = filterSlot(w, h, sp.sigmas[k]);
                passes.push({ pipe: "fh", off: fs, bufs: [g[k], B.tmp], n: w * h }, { pipe: "fv", off: fs, bufs: [B.tmp, g[k + 1]], n: w * h });
            }
            for (let k = 1; k < sp.levels; k++) {
                const withGrad = k >= 1 && k < 1 + d;
                const off = slot((u) => { u[0] = w; u[1] = h; u[7] = withGrad ? 1 : 0; });
                passes.push({ pipe: "dog", off, bufs: [g[k], g[k - 1], B.dog[k], withGrad ? this.octaves[i].got[k - 1] : B.tmp], n: w * h });
            }
            for (let k = 2; k < sp.levels - 1; k++) {
                const off = slot((u, f) => { u[0] = w; u[1] = h; u[5] = i * d + (k - 2); u[6] = this.listCap; f[8] = t0; f[9] = Math.fround(peak); f[10] = te; });
                passes.push({ pipe: "key", off, bufs: [B.dog[k - 1], B.dog[k], B.dog[k + 1], this.count, this.list], n: [w, h] });
            }
        }
        const uniformBytes = slots.length * SLOT;
        if (!this.uniform || this.uniform.size < uniformBytes) {
            this.uniform?.destroy();
            this.uniform = dev.createBuffer({ size: Math.max(uniformBytes, 64 * SLOT), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        }
        const all = new Uint8Array(uniformBytes);
        slots.forEach((s, i) => all.set(new Uint8Array(s), i * SLOT));
        dev.queue.writeBuffer(this.uniform, 0, all);
        dev.queue.writeBuffer(this.count, 0, new Uint32Array([0]));
        const enc = dev.createCommandEncoder();
        for (const ps of passes) {
            const pass = enc.beginComputePass();
            pass.setPipeline(this.pipes[ps.pipe]);
            pass.setBindGroup(0, dev.createBindGroup({
                layout: this.layouts[ps.pipe],
                entries: [{ binding: 0, resource: { buffer: this.uniform, size: SLOT } }, ...ps.bufs.map((b, j) => ({ binding: j + 1, resource: { buffer: b } }))],
            }), [ps.off]);
            if (Array.isArray(ps.n))
                pass.dispatchWorkgroups(Math.ceil(ps.n[0] / 8), Math.ceil(ps.n[1] / 8));
            else
                this.dispatch(pass, Math.ceil(ps.n / WG));
            pass.end();
        }
        dev.queue.submit([enc.finish()]);
        // The keypoint list, per level in SiftGPU's row order, cut to the coarsest levels (TruncateMethod 1).
        const total = new Uint32Array(await this.read(this.count, 4))[0];
        const found = Math.min(total, this.listCap);
        const raw = new Float32Array(found ? await this.read(this.list, found * 32) : new ArrayBuffer(0));
        const nlev = noct * d;
        const perLevel = Array.from({ length: nlev }, () => []);
        for (let s = 0; s < found; s++)
            perLevel[raw[8 * s + 6]].push(s);
        for (const l of perLevel)
            l.sort((a, b) => raw[8 * a + 1] - raw[8 * b + 1] || raw[8 * a] - raw[8 * b]);
        const counts = perLevel.map((l) => l.length);
        const detected = counts.slice();
        let featureNum = 0;
        for (let i = noct - 1; i >= 0; i--)
            for (let j = d - 1; j >= 0; j--) {
                const idx = i * d + j;
                if (maxFeatures > 0 && featureNum > maxFeatures) {
                    counts[idx] = 0;
                    continue;
                }
                featureNum += counts[idx];
            }
        for (let i = 0; maxFeatures > 0 && i < nlev && featureNum - counts[i] > maxFeatures; i++) {
            featureNum -= counts[i];
            counts[i] = 0;
        }
        // Keys: x, y in octave pixels (centres at + 0.5, sub-pixel offsets added), sigma scaled by the sub-scale offset.
        const sigmaStep = Math.fround(Math.pow(2, 1 / d));
        const starts = [];
        const keyData = new Float32Array(Math.max(4, featureNum * 4));
        let nk = 0;
        for (let idx = 0; idx < nlev; idx++) {
            starts.push(nk);
            const sigma = sp.levelSigma((idx % d) + sp.levelMin + 1);
            for (let q = 0; q < counts[idx]; q++, nk++) {
                const s = perLevel[idx][q];
                keyData[4 * nk] = Math.fround(Math.fround(raw[8 * s] + 0.5) + raw[8 * s + 2]);
                keyData[4 * nk + 1] = Math.fround(Math.fround(raw[8 * s + 1] + 0.5) + raw[8 * s + 3]);
                keyData[4 * nk + 2] = Math.fround(sigma * Math.fround(Math.pow(sigmaStep, raw[8 * s + 4])));
            }
        }
        starts.push(nk);
        if (nk === 0)
            return { keypoints: new Float32Array(0), descriptors: new Uint8Array(0), count: 0, detected };
        this.ensureFeatures(2 * nk);
        dev.queue.writeBuffer(this.keys, 0, keyData, 0, nk * 4);
        const levelPasses = (pipe, n, bufs, perItem, base, extra) => {
            const sl = [];
            const jobs = [];
            for (let idx = 0; idx < nlev; idx++) {
                const cnt = n(idx);
                if (!cnt)
                    continue;
                const o = this.octaves[Math.floor(idx / d)];
                const ab = new ArrayBuffer(SLOT), u = new Uint32Array(ab), f = new Float32Array(ab);
                u[0] = o.w;
                u[1] = o.h;
                u[5] = base[idx];
                u[6] = cnt;
                extra(u, f);
                sl.push(ab);
                jobs.push({ off: (sl.length - 1) * SLOT, idx, n: cnt });
            }
            const bytes = new Uint8Array(sl.length * SLOT);
            sl.forEach((s, i) => bytes.set(new Uint8Array(s), i * SLOT));
            if (bytes.length)
                dev.queue.writeBuffer(this.uniform, 0, bytes);
            const e = dev.createCommandEncoder();
            for (const job of jobs) {
                const o = this.octaves[Math.floor(job.idx / d)];
                const pass = e.beginComputePass();
                pass.setPipeline(this.pipes[pipe]);
                pass.setBindGroup(0, dev.createBindGroup({
                    layout: this.layouts[pipe],
                    entries: [{ binding: 0, resource: { buffer: this.uniform, size: SLOT } }, ...bufs(o, job.idx % d).map((b, j) => ({ binding: j + 1, resource: { buffer: b } }))],
                }), [job.off]);
                this.dispatch(pass, Math.ceil((job.n * perItem) / WG));
                pass.end();
            }
            dev.queue.submit([e.finish()]);
        };
        // Orientations from the gradient of Gaussian level 1 + j (got[j]) of the keypoint's octave.
        levelPasses("ori", (idx) => starts[idx + 1] - starts[idx], (o, j) => [o.got[j], this.keys, this.orient], 1, starts, (_u, f) => { f[13] = 1.5; f[14] = 1.5 * 2; });
        const packed = new Uint32Array(await this.read(this.orient, nk * 4));
        const factor = (2 * Math.PI) / 65535;
        const fstarts = [];
        const featData = new Float32Array(2 * nk * 4);
        let nf = 0;
        for (let idx = 0; idx < nlev; idx++) {
            fstarts.push(nf);
            for (let q = starts[idx]; q < starts[idx + 1]; q++) {
                const o1 = packed[q] & 0xffff, o2 = packed[q] >>> 16;
                if (o1 === 65535)
                    continue;
                featData.set([keyData[4 * q], keyData[4 * q + 1], keyData[4 * q + 2], Math.fround(factor * o1)], 4 * nf++);
                if (o2 !== 65535 && o2 !== o1)
                    featData.set([keyData[4 * q], keyData[4 * q + 1], keyData[4 * q + 2], Math.fround(factor * o2)], 4 * nf++);
            }
        }
        fstarts.push(nf);
        if (nf === 0)
            return { keypoints: new Float32Array(0), descriptors: new Uint8Array(0), count: 0, detected };
        dev.queue.writeBuffer(this.feats, 0, featData, 0, nf * 4);
        levelPasses("des", (idx) => fstarts[idx + 1] - fstarts[idx], (o, j) => [o.got[j], this.feats, this.des], 16, fstarts, (_u, f) => { f[15] = 3; });
        {
            const ab = new ArrayBuffer(SLOT);
            new Uint32Array(ab)[6] = nf;
            dev.queue.writeBuffer(this.uniform, 0, ab);
            const e = dev.createCommandEncoder();
            const pass = e.beginComputePass();
            pass.setPipeline(this.pipes.norm);
            pass.setBindGroup(0, dev.createBindGroup({ layout: this.layouts.norm, entries: [{ binding: 0, resource: { buffer: this.uniform, size: SLOT } }, { binding: 1, resource: { buffer: this.des } }] }), [0]);
            this.dispatch(pass, Math.ceil(nf / WG));
            pass.end();
            dev.queue.submit([e.finish()]);
        }
        const desc = new Float32Array(await this.read(this.des, nf * 512));
        // DownloadKeypoints, then COLMAP's FeatureKeypoint(x, y, scale, orientation) and its descriptor conversion.
        const keypoints = new Float32Array(nf * 6);
        const descriptors = new Uint8Array(nf * 128);
        const twopi = 2 * Math.PI;
        for (let idx = 0; idx < nlev; idx++) {
            const oct = this.octaves[Math.floor(idx / d)].o;
            const os = oct >= 0 ? 1 << oct : 1 / (1 << -oct);
            for (let q = fstarts[idx]; q < fstarts[idx + 1]; q++) {
                const x = Math.fround(Math.fround(os * Math.fround(featData[4 * q] - 0.5)) + 0.5);
                const y = Math.fround(Math.fround(os * Math.fround(featData[4 * q + 1] - 0.5)) + 0.5);
                const s = Math.fround(os * featData[4 * q + 2]);
                const o = Math.fround((twopi - featData[4 * q + 3]) % twopi);
                const c = Math.cos(o), sn = Math.sin(o);
                keypoints.set([x, y, s * c, -s * sn, s * sn, s * c], 6 * q);
                // L1RootNormalizeFeatureDescriptors, FeatureDescriptorsToUnsignedByte.
                let l1 = 0;
                for (let k = 0; k < 128; k++)
                    l1 += Math.abs(desc[128 * q + k]);
                for (let k = 0; k < 128; k++) {
                    const v = l1 > 0 ? Math.sqrt(desc[128 * q + k] / l1) : 0;
                    descriptors[128 * q + k] = Math.min(255, Math.round(512 * Math.fround(v)));
                }
            }
        }
        return { keypoints, descriptors, count: nf, detected };
    }
    /** Linear dispatches beyond 65,535 workgroups go over a second dimension (the shaders index g.x + g.y nw.x WG). */
    dispatch(pass, groups) {
        if (groups <= 0)
            return;
        const x = Math.min(groups, 65535);
        pass.dispatchWorkgroups(x, Math.ceil(groups / x));
    }
}
/** COLMAP's Bitmap::CloneAsGrey on RGBA pixels: .2126 R + .7152 G + .0722 B + .5 in single precision, truncated. */
export function greyFromRgba(rgba, width, height) {
    const out = new Uint8Array(width * height);
    const f = Math.fround;
    const a = f(0.2126), b = f(0.7152), c = f(0.0722);
    for (let i = 0, j = 0; i < out.length; i++, j += 4) {
        out[i] = Math.trunc(f(f(f(f(a * rgba[j]) + f(b * rgba[j + 1])) + f(c * rgba[j + 2])) + 0.5));
    }
    return out;
}
//# sourceMappingURL=sift-gpu.js.map