// Bundle adjustment on WebGPU: the solver of solveBundleCpu (src/bundle-adjustment.ts) with the
// residuals, Jacobians, point elimination, reduced camera system and its factorisation on the GPU,
// all in double-float (hi + lo f32 pairs, about 48 bits). The CPU keeps the trust region, Ceres'
// tests, and the frame and camera parameters in f64; the points stay on the GPU.
//
// Reduced system: a block of columns per frame (its tangent components, then the variable
// parameters of a camera that only this frame uses, at most 8), then the columns of cameras
// shared by several frames (at most 4 in all). Losses: trivial and Huber.
import { DF, checkFloatPairs } from "./centre-solve-gpu.js";
import { createDenseSolver, prepareDenseSolver } from "./dense-solve-gpu.js";
import { FrameMode, Loss, Termination, bundleLayout, lossRho, observe, quaternionMatrix, quaternionPlus, } from "./bundle-adjustment.js";
const WGSL = /* wgsl */ `
${DF}
struct Params {
  no: u32, np: u32, nf: u32, n: u32,
  nsh: u32, shOff: u32, wb: u32, strideJ: u32,
  strideP: u32, lossType: u32, flags: u32, npairs: u32,
  curPts: u32, candPts: u32, partOff: u32, nfp: u32,
  mObs: u32, mCam: u32, mCamCols: u32, mFrame: u32,
  mFrameCols: u32, mPtCsr: u32, mPtObs: u32, mPairs: u32,
  mPairEnt: u32, mFrObs: u32, fpOff: u32, pad2: u32,
  fXy: u32, fMt: u32, fMtC: u32, fCam: u32,
  fCamC: u32, fScaleP: u32, fScaleC: u32, fDiagP: u32,
  fDiagC: u32, vB: u32, vG: u32, vY: u32,
  lossA: vec2<f32>, lossB: vec2<f32>,
  invRadius: vec2<f32>, minDiag: f32, maxDiag: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> mt: array<u32>;
@group(0) @binding(2) var<storage, read_write> fdata: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> pts: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> J: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> pout: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> S: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> vecs: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> part: array<vec2<f32>>;

const ZERO = vec2<f32>(0.0, 0.0);
const ONE = vec2<f32>(1.0, 0.0);
const TWO = vec2<f32>(2.0, 0.0);
const HALF = vec2<f32>(0.5, 0.0);
const NONE = 0xffffffffu;

fn dfSub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return dfAdd(a, -b); }
fn dfFma(acc: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return dfAdd(acc, dfMul(a, b)); }
fn dfGt(a: vec2<f32>, b: vec2<f32>) -> bool { return a.x > b.x || (a.x == b.x && a.y > b.y); }
fn dfAbs(a: vec2<f32>) -> vec2<f32> { return select(a, -a, a.x < 0.0); }
fn clampDiag(v: vec2<f32>) -> vec2<f32> {
  if (v.x < P.minDiag) { return vec2<f32>(P.minDiag, 0.0); }
  if (v.x > P.maxDiag) { return vec2<f32>(P.maxDiag, 0.0); }
  return v;
}

// Observation state: corrected residual R, rho, corrected Jacobians (unscaled): JP 2x3, JF 2x6
// (rotation 0-2, translation 3-5), JC 2 x number of camera parameters (row stride NPAR).
var<private> R: array<vec2<f32>, 2>;
var<private> RHO0: vec2<f32>;
var<private> JP: array<vec2<f32>, 6>;
var<private> JF: array<vec2<f32>, 12>;
var<private> JC: array<vec2<f32>, 10>;
var<private> NPAR: u32;

fn observe(k: u32, cand: bool, jac: bool) -> bool {
  let o = P.mObs + 4u * k;
  let fi = mt[o]; let ci = mt[o + 1u]; let pi = mt[o + 2u];
  let fb = select(P.fMt, P.fMtC, cand) + 12u * fi;
  let pb = select(P.curPts, P.candPts, cand) + 3u * pi;
  let X0 = pts[pb]; let X1 = pts[pb + 1u]; let X2 = pts[pb + 2u];
  var M: array<vec2<f32>, 9>;
  for (var e = 0u; e < 9u; e++) { M[e] = fdata[fb + e]; }
  var y: array<vec2<f32>, 3>;
  for (var e = 0u; e < 3u; e++) { y[e] = dfAdd(dfAdd(dfMul(M[3u * e], X0), dfMul(M[3u * e + 1u], X1)), dfMul(M[3u * e + 2u], X2)); }
  let pc0 = dfAdd(y[0], fdata[fb + 9u]); let pc1 = dfAdd(y[1], fdata[fb + 10u]); let pc2 = dfAdd(y[2], fdata[fb + 11u]);
  let cb = P.mCam + 4u * ci;
  let model = mt[cb]; let po = select(P.fCam, P.fCamC, cand) + mt[cb + 1u];
  NPAR = mt[cb + 2u];
  if (!(pc2.x >= 2.220446049250313e-16)) {
    R[0] = ZERO; R[1] = ZERO; RHO0 = ZERO;
    if (jac) {
      for (var e = 0u; e < 6u; e++) { JP[e] = ZERO; }
      for (var e = 0u; e < 12u; e++) { JF[e] = ZERO; }
      for (var e = 0u; e < 10u; e++) { JC[e] = ZERO; }
    }
    return false;
  }
  let iz = dfDiv(ONE, pc2);
  let u = dfMul(pc0, iz); let v = dfMul(pc1, iz);
  var fx = fdata[po]; var fy = fx; var cx = fdata[po + 1u]; var cy = fdata[po + 2u];
  if (model == 1u) { fy = fdata[po + 1u]; cx = fdata[po + 2u]; cy = fdata[po + 3u]; }
  let r2 = dfAdd(dfMul(u, u), dfMul(v, v));
  var d = ZERO; var gu = ZERO; var gv = ZERO;
  if (model == 2u) {
    let k1 = fdata[po + 3u];
    d = dfMul(k1, r2); gu = dfMul(TWO, dfMul(k1, u)); gv = dfMul(TWO, dfMul(k1, v));
  } else if (model == 3u) {
    let k1 = fdata[po + 3u]; let k2 = fdata[po + 4u];
    d = dfAdd(dfMul(k1, r2), dfMul(k2, dfMul(r2, r2)));
    let t = dfAdd(k1, dfMul(TWO, dfMul(k2, r2)));
    gu = dfMul(TWO, dfMul(u, t)); gv = dfMul(TWO, dfMul(v, t));
  }
  let g = dfAdd(ONE, d);
  let xd = dfAdd(u, dfMul(u, d)); let yd = dfAdd(v, dfMul(v, d));
  let r0 = dfSub(dfAdd(dfMul(fx, xd), cx), fdata[P.fXy + 2u * k]);
  let r1 = dfSub(dfAdd(dfMul(fy, yd), cy), fdata[P.fXy + 2u * k + 1u]);
  let s = dfAdd(dfMul(r0, r0), dfMul(r1, r1));
  var rho0 = s; var sr = ONE;
  if (P.lossType == 3u && dfGt(s, P.lossB)) {
    let rn = dfSqrt(s);
    rho0 = dfSub(dfMul(TWO, dfMul(P.lossA, rn)), P.lossB);
    sr = dfSqrt(dfDiv(P.lossA, rn));
  }
  R[0] = dfMul(sr, r0); R[1] = dfMul(sr, r1); RHO0 = rho0;
  if (!jac) { return true; }
  let a00 = dfMul(sr, dfMul(fx, dfAdd(g, dfMul(u, gu)))); let a01 = dfMul(sr, dfMul(fx, dfMul(u, gv)));
  let a10 = dfMul(sr, dfMul(fy, dfMul(v, gu))); let a11 = dfMul(sr, dfMul(fy, dfAdd(g, dfMul(v, gv))));
  var A: array<vec2<f32>, 6>;
  A[0] = dfMul(a00, iz); A[1] = dfMul(a01, iz); A[2] = -dfMul(dfAdd(dfMul(a00, u), dfMul(a01, v)), iz);
  A[3] = dfMul(a10, iz); A[4] = dfMul(a11, iz); A[5] = -dfMul(dfAdd(dfMul(a10, u), dfMul(a11, v)), iz);
  for (var e = 0u; e < 2u; e++) {
    for (var h = 0u; h < 3u; h++) {
      JP[3u * e + h] = dfAdd(dfAdd(dfMul(A[3u * e], M[h]), dfMul(A[3u * e + 1u], M[3u + h])), dfMul(A[3u * e + 2u], M[6u + h]));
    }
    let b0 = A[3u * e]; let b1 = A[3u * e + 1u]; let b2 = A[3u * e + 2u];
    JF[6u * e] = dfMul(-TWO, dfSub(dfMul(b1, y[2]), dfMul(b2, y[1])));
    JF[6u * e + 1u] = dfMul(-TWO, dfSub(dfMul(b2, y[0]), dfMul(b0, y[2])));
    JF[6u * e + 2u] = dfMul(-TWO, dfSub(dfMul(b0, y[1]), dfMul(b1, y[0])));
    JF[6u * e + 3u] = b0; JF[6u * e + 4u] = b1; JF[6u * e + 5u] = b2;
  }
  for (var e = 0u; e < 10u; e++) { JC[e] = ZERO; }
  let n = NPAR;
  if (model == 1u) {
    JC[0] = dfMul(sr, xd); JC[n + 1u] = dfMul(sr, yd); JC[2] = sr; JC[n + 3u] = sr;
  } else {
    JC[0] = dfMul(sr, xd); JC[n] = dfMul(sr, yd); JC[1] = sr; JC[n + 2u] = sr;
    if (model >= 2u) {
      JC[3] = dfMul(sr, dfMul(fx, dfMul(u, r2))); JC[n + 3u] = dfMul(sr, dfMul(fy, dfMul(v, r2)));
    }
    if (model == 3u) {
      let r4 = dfMul(r2, r2);
      JC[4] = dfMul(sr, dfMul(fx, dfMul(u, r4))); JC[n + 4u] = dfMul(sr, dfMul(fy, dfMul(v, r4)));
    }
  }
  return true;
}

var<workgroup> red: array<vec2<f32>, 256>;
var<workgroup> red2: array<vec2<f32>, 256>;

fn reduce2(li: u32, a: vec2<f32>, b: vec2<f32>) {
  red[li] = a; red2[li] = b;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s /= 2u) {
    if (li < s) { red[li] = dfAdd(red[li], red[li + s]); red2[li] = dfAdd(red2[li], red2[li + s]); }
    workgroupBarrier();
  }
}

// Per observation at the current state: the cost (partials), and the corrected Jacobians, scaled
// (flags bit 0: raw, scaling one), for the reduced columns: block (2 x wb), shared (2 x nsh),
// point (2 x 3), then the residual (2); z and Z follow (pointKernel).
@compute @workgroup_size(256)
fn obsKernel(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let k = gid.x + gid.y * nw.x * 256u;
  var cost = ZERO;
  if (k < P.no) {
    observe(k, false, true);
    cost = dfMul(HALF, RHO0);
    let raw = (P.flags & 1u) != 0u;
    let base = k * P.strideJ;
    let o = P.mObs + 4u * k;
    let fi = mt[o]; let ci = mt[o + 1u]; let pi = mt[o + 2u];
    let fr = P.mFrame + 4u * fi; let boff = mt[fr]; let w = mt[fr + 1u];
    for (var c = 0u; c < P.wb; c++) {
      var v0 = ZERO; var v1 = ZERO;
      if (c < w) {
        let code = mt[P.mFrameCols + 8u * fi + c];
        if (code < 6u) { v0 = JF[code]; v1 = JF[6u + code]; } else { v0 = JC[code - 8u]; v1 = JC[NPAR + code - 8u]; }
        if (!raw) { let sc = fdata[P.fScaleC + boff + c]; v0 = dfMul(v0, sc); v1 = dfMul(v1, sc); }
      }
      J[base + c] = v0; J[base + P.wb + c] = v1;
    }
    let sb = base + 2u * P.wb;
    for (var s = 0u; s < P.nsh; s++) {
      var v0 = ZERO; var v1 = ZERO;
      for (var i = 0u; i < NPAR; i++) {
        if (mt[P.mCamCols + 8u * ci + i] == s) {
          v0 = JC[i]; v1 = JC[NPAR + i];
          if (!raw) { let sc = fdata[P.fScaleC + P.shOff + s]; v0 = dfMul(v0, sc); v1 = dfMul(v1, sc); }
        }
      }
      J[sb + s] = v0; J[sb + P.nsh + s] = v1;
    }
    let pb = sb + 2u * P.nsh;
    for (var e = 0u; e < 6u; e++) {
      var v = JP[e];
      if (!raw) { v = dfMul(v, fdata[P.fScaleP + 3u * pi + e % 3u]); }
      J[pb + e] = v;
    }
    J[pb + 6u] = R[0]; J[pb + 7u] = R[1];
  }
  reduce2(li, cost, ZERO);
  if (li == 0u) { part[P.partOff + wg.x + wg.y * nw.x] = red[0]; }
}

// Per variable point: H = Jp^T Jp + D (scaled, damped), b = Jp^T r, C = Jsh^T Jp; H^-1, the
// gradient's largest entry, and per observation z = Jp H^-1 b and Z = Jp H^-1 C^T. Raw (flags
// bit 0): only the squared column norms. pout: Hinv 6, b 3, C 12, y 3, column norms 3, |g| 1.
@compute @workgroup_size(64)
fn pointKernel(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let j = gid.x + gid.y * nw.x * 64u;
  if (j >= P.np) { return; }
  let t0 = mt[P.mPtCsr + j]; let t1 = mt[P.mPtCsr + j + 1u];
  if (t0 == t1) { return; }
  var H: array<vec2<f32>, 6>; var b: array<vec2<f32>, 3>; var C: array<vec2<f32>, 12>; var cn: array<vec2<f32>, 3>;
  let off = 2u * P.wb + 2u * P.nsh;
  for (var t = t0; t < t1; t++) {
    let k = mt[P.mPtObs + t]; let base = k * P.strideJ; let pb = base + off;
    var p: array<vec2<f32>, 6>;
    for (var e = 0u; e < 6u; e++) { p[e] = J[pb + e]; }
    let r0 = J[pb + 6u]; let r1 = J[pb + 7u];
    H[0] = dfFma(dfFma(H[0], p[0], p[0]), p[3], p[3]);
    H[1] = dfFma(dfFma(H[1], p[0], p[1]), p[3], p[4]);
    H[2] = dfFma(dfFma(H[2], p[0], p[2]), p[3], p[5]);
    H[3] = dfFma(dfFma(H[3], p[1], p[1]), p[4], p[4]);
    H[4] = dfFma(dfFma(H[4], p[1], p[2]), p[4], p[5]);
    H[5] = dfFma(dfFma(H[5], p[2], p[2]), p[5], p[5]);
    for (var h = 0u; h < 3u; h++) { b[h] = dfFma(dfFma(b[h], p[h], r0), p[3u + h], r1); }
    for (var s = 0u; s < P.nsh; s++) {
      let q0 = J[base + 2u * P.wb + s]; let q1 = J[base + 2u * P.wb + P.nsh + s];
      for (var h = 0u; h < 3u; h++) { C[3u * s + h] = dfFma(dfFma(C[3u * s + h], q0, p[h]), q1, p[3u + h]); }
    }
  }
  cn[0] = H[0]; cn[1] = H[3]; cn[2] = H[5];
  let po = j * P.strideP;
  for (var h = 0u; h < 3u; h++) { pout[po + 24u + h] = cn[h]; }
  if ((P.flags & 1u) != 0u) {
    // Jacobi scaling 1 / (1 + |column|) from the raw Jacobian (flags bit 2: scaling on).
    for (var h = 0u; h < 3u; h++) {
      fdata[P.fScaleP + 3u * j + h] = select(ONE, dfDiv(ONE, dfAdd(ONE, dfSqrt(cn[h]))), (P.flags & 4u) != 0u);
    }
    return;
  }
  var dg: array<vec2<f32>, 3>;
  for (var h = 0u; h < 3u; h++) {
    if ((P.flags & 2u) != 0u) { dg[h] = clampDiag(cn[h]); fdata[P.fDiagP + 3u * j + h] = dg[h]; }
    else { dg[h] = fdata[P.fDiagP + 3u * j + h]; }
  }
  H[0] = dfFma(H[0], dg[0], P.invRadius); H[3] = dfFma(H[3], dg[1], P.invRadius); H[5] = dfFma(H[5], dg[2], P.invRadius);
  // The block scaled by a power of two (exact) to a largest diagonal entry in [1, 2) before the
  // cofactors: double-float numbers have single precision's exponent range, and the determinant,
  // cubic in the entries, of a small or nearly singular block (a far point, a short baseline at a
  // large radius) would otherwise underflow, or lose its low word, where a double keeps it.
  let sd = max(H[0].x, max(H[3].x, H[5].x));
  let eb = (bitcast<u32>(sd) >> 23u) & 0xffu;
  let sc = select(1.0, bitcast<f32>((254u - eb) << 23u), sd > 0.0 && eb >= 1u && eb <= 253u);
  var Hs: array<vec2<f32>, 6>;
  for (var e = 0u; e < 6u; e++) { Hs[e] = H[e] * sc; }
  let c00 = dfSub(dfMul(Hs[3], Hs[5]), dfMul(Hs[4], Hs[4]));
  let c01 = dfSub(dfMul(Hs[2], Hs[4]), dfMul(Hs[1], Hs[5]));
  let c02 = dfSub(dfMul(Hs[1], Hs[4]), dfMul(Hs[2], Hs[3]));
  let det = dfAdd(dfAdd(dfMul(Hs[0], c00), dfMul(Hs[1], c01)), dfMul(Hs[2], c02));
  let id = dfDiv(ONE, det) * sc;
  var I: array<vec2<f32>, 6>;
  I[0] = dfMul(c00, id); I[1] = dfMul(c01, id); I[2] = dfMul(c02, id);
  I[3] = dfMul(dfSub(dfMul(Hs[0], Hs[5]), dfMul(Hs[2], Hs[2])), id);
  I[4] = dfMul(dfSub(dfMul(Hs[1], Hs[2]), dfMul(Hs[0], Hs[4])), id);
  I[5] = dfMul(dfSub(dfMul(Hs[0], Hs[3]), dfMul(Hs[1], Hs[1])), id);
  for (var e = 0u; e < 6u; e++) { pout[po + e] = I[e]; }
  for (var h = 0u; h < 3u; h++) { pout[po + 6u + h] = b[h]; }
  for (var e = 0u; e < 3u * P.nsh; e++) { pout[po + 9u + e] = C[e]; }
  // Largest gradient entry |b_h / scale_h| (gradient of the unscaled problem).
  var gm = 0.0;
  for (var h = 0u; h < 3u; h++) { let g = dfDiv(b[h], fdata[P.fScaleP + 3u * j + h]); gm = max(gm, abs(g.x)); }
  pout[po + 27u] = vec2<f32>(gm, 0.0);
  // u = H^-1 b, V = H^-1 C^T; per observation z = Jp u, Z = Jp V.
  let i00 = I[0]; let i01 = I[1]; let i02 = I[2]; let i11 = I[3]; let i12 = I[4]; let i22 = I[5];
  let u0 = dfAdd(dfAdd(dfMul(i00, b[0]), dfMul(i01, b[1])), dfMul(i02, b[2]));
  let u1 = dfAdd(dfAdd(dfMul(i01, b[0]), dfMul(i11, b[1])), dfMul(i12, b[2]));
  let u2 = dfAdd(dfAdd(dfMul(i02, b[0]), dfMul(i12, b[1])), dfMul(i22, b[2]));
  var V: array<vec2<f32>, 12>;
  for (var s = 0u; s < P.nsh; s++) {
    let c0 = C[3u * s]; let c1 = C[3u * s + 1u]; let c2 = C[3u * s + 2u];
    V[3u * s] = dfAdd(dfAdd(dfMul(i00, c0), dfMul(i01, c1)), dfMul(i02, c2));
    V[3u * s + 1u] = dfAdd(dfAdd(dfMul(i01, c0), dfMul(i11, c1)), dfMul(i12, c2));
    V[3u * s + 2u] = dfAdd(dfAdd(dfMul(i02, c0), dfMul(i12, c1)), dfMul(i22, c2));
  }
  for (var t = t0; t < t1; t++) {
    let k = mt[P.mPtObs + t]; let pb = k * P.strideJ + off;
    var p: array<vec2<f32>, 6>;
    for (var e = 0u; e < 6u; e++) { p[e] = J[pb + e]; }
    J[pb + 8u] = dfAdd(dfAdd(dfMul(p[0], u0), dfMul(p[1], u1)), dfMul(p[2], u2));
    J[pb + 9u] = dfAdd(dfAdd(dfMul(p[3], u0), dfMul(p[4], u1)), dfMul(p[5], u2));
    for (var s = 0u; s < P.nsh; s++) {
      J[pb + 10u + s] = dfAdd(dfAdd(dfMul(p[0], V[3u * s]), dfMul(p[1], V[3u * s + 1u])), dfMul(p[2], V[3u * s + 2u]));
      J[pb + 10u + P.nsh + s] = dfAdd(dfAdd(dfMul(p[3], V[3u * s]), dfMul(p[4], V[3u * s + 1u])), dfMul(p[5], V[3u * s + 2u]));
    }
  }
}

// One workgroup per frame, one thread per output entry, each summing over the frame's
// observations: the frame block of S (before the points' coupling, damped), its right-hand
// side (b - sum Jb^T z), its gradient, the block x shared columns of S; and the frame's partial
// sums for the shared columns. Raw (flags bit 0): the squared column norms only, into vecs[vG].
@compute @workgroup_size(256)
fn frameKernel(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
               @builtin(num_workgroups) nw: vec3<u32>) {
  let f = wg.x + wg.y * nw.x;
  if (f >= P.nf) { return; }
  let fr = P.mFrame + 4u * f; let boff = mt[fr]; let w = mt[fr + 1u]; let t0 = mt[fr + 2u]; let t1 = mt[fr + 3u];
  let ns = P.nsh; let wb = P.wb; let n = P.n;
  let raw = (P.flags & 1u) != 0u;
  // Entries: [0, w*w) S block; w b; w gradient; w*ns S block x shared; then shared partials:
  // ns*ns S, ns b, ns gradient, ns column norms.
  let eS = w * w; let eB = eS + w; let eG = eB + w; let eX = eG + w * ns;
  let qS = eX + ns * ns; let qB = qS + ns; let qG = qB + ns; let qN = qG + ns;
  let e = li;
  if (e >= qN) { return; }
  let zoff = 2u * wb + 2u * ns + 8u;
  var acc = ZERO;
  for (var t = t0; t < t1; t++) {
    let k = mt[P.mFrObs + t]; let base = k * P.strideJ; let pv = (mt[P.mObs + 4u * k + 3u] & 1u) != 0u;
    let sb = base + 2u * wb; let pb = sb + 2u * ns;
    if (e < eS) {
      let r = e / w; let c = e % w;
      acc = dfFma(dfFma(acc, J[base + r], J[base + c]), J[base + wb + r], J[base + wb + c]);
    } else if (e < eG) {
      let r = select(e - eB, e - eS, e < eB);
      acc = dfFma(dfFma(acc, J[base + r], J[pb + 6u]), J[base + wb + r], J[pb + 7u]);
      if (e < eB && pv) { acc = dfSub(dfSub(acc, dfMul(J[base + r], J[base + zoff])), dfMul(J[base + wb + r], J[base + zoff + 1u])); }
    } else if (e < eX) {
      let r = (e - eG) / ns; let s = (e - eG) % ns;
      acc = dfFma(dfFma(acc, J[base + r], J[sb + s]), J[base + wb + r], J[sb + ns + s]);
      if (pv) { acc = dfSub(dfSub(acc, dfMul(J[base + r], J[base + zoff + 2u + s])), dfMul(J[base + wb + r], J[base + zoff + 2u + ns + s])); }
    } else if (e < qS) {
      let s = (e - eX) / ns; let q = (e - eX) % ns;
      acc = dfFma(dfFma(acc, J[sb + s], J[sb + q]), J[sb + ns + s], J[sb + ns + q]);
      if (pv) { acc = dfSub(dfSub(acc, dfMul(J[sb + s], J[base + zoff + 2u + q])), dfMul(J[sb + ns + s], J[base + zoff + 2u + ns + q])); }
    } else if (e < qG) {
      let s = select(e - qB, e - qS, e < qB);
      acc = dfFma(dfFma(acc, J[sb + s], J[pb + 6u]), J[sb + ns + s], J[pb + 7u]);
      if (e < qB && pv) { acc = dfSub(dfSub(acc, dfMul(J[sb + s], J[base + zoff])), dfMul(J[sb + ns + s], J[base + zoff + 1u])); }
    } else {
      let s = e - qG;
      acc = dfFma(dfFma(acc, J[sb + s], J[sb + s]), J[sb + ns + s], J[sb + ns + s]);
    }
  }
  let fp = P.fpOff + f * P.nfp;
  if (e < eS) {
    let r = e / w; let c = e % w;
    if (raw) { if (r == c) { vecs[P.vG + boff + r] = acc; } return; }
    var v = acc;
    if (r == c) {
      var dg = ZERO;
      if ((P.flags & 2u) != 0u) { dg = clampDiag(acc); fdata[P.fDiagC + boff + r] = dg; } else { dg = fdata[P.fDiagC + boff + r]; }
      v = dfFma(v, dg, P.invRadius);
    }
    S[(boff + r) * n + boff + c] = v;
  } else if (e < eB) {
    if (!raw) { vecs[P.vB + boff + e - eS] = acc; }
  } else if (e < eG) {
    if (!raw) { let r = e - eB; vecs[P.vG + boff + r] = dfDiv(acc, fdata[P.fScaleC + boff + r]); }
  } else if (e < eX) {
    if (!raw) {
      let r = (e - eG) / ns; let s = (e - eG) % ns;
      S[(boff + r) * n + P.shOff + s] = acc; S[(P.shOff + s) * n + boff + r] = acc;
    }
  } else {
    part[fp + e - eX] = acc;
  }
}

// One workgroup: the shared columns from the frames' partial sums (one thread per entry).
@compute @workgroup_size(64)
fn sharedKernel(@builtin(local_invocation_index) li: u32) {
  let ns = P.nsh; let n = P.n;
  let qS = ns * ns; let qB = qS + ns; let qG = qB + ns; let qN = qG + ns;
  if (li >= qN) { return; }
  var acc = ZERO;
  for (var f = 0u; f < P.nf; f++) { acc = dfAdd(acc, part[P.fpOff + f * P.nfp + li]); }
  let raw = (P.flags & 1u) != 0u;
  if (li < qS) {
    let s = li / ns; let q = li % ns;
    if (raw) { return; }
    var v = acc;
    if (s == q) {
      // The column norm is the entry before the points' coupling: from the last partials.
      var cn = ZERO;
      for (var f = 0u; f < P.nf; f++) { cn = dfAdd(cn, part[P.fpOff + f * P.nfp + qG + s]); }
      var dg = ZERO;
      if ((P.flags & 2u) != 0u) { dg = clampDiag(cn); fdata[P.fDiagC + P.shOff + s] = dg; } else { dg = fdata[P.fDiagC + P.shOff + s]; }
      v = dfFma(v, dg, P.invRadius);
    }
    S[(P.shOff + s) * n + P.shOff + q] = v;
  } else if (li < qB) {
    if (!raw) { vecs[P.vB + P.shOff + li - qS] = acc; }
  } else if (li < qG) {
    let s = li - qB;
    if (!raw) { vecs[P.vG + P.shOff + s] = dfDiv(acc, fdata[P.fScaleC + P.shOff + s]); }
  } else {
    if (raw) { vecs[P.vG + P.shOff + li - qG] = acc; }
  }
}

// One workgroup per pair of frame blocks (bi <= bj) sharing variable points; thread (r, c):
// S[bi r][bj c] -= sum over the shared points of Jb_a^T G Jb_b, G = Jp_a H^-1 Jp_b^T (2 x 2).
var<workgroup> sG: array<vec2<f32>, 128>;
var<workgroup> sA: array<vec2<f32>, 512>;
var<workgroup> sB: array<vec2<f32>, 512>;
@compute @workgroup_size(64)
fn pairKernel(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nw: vec3<u32>) {
  let q = wg.x + wg.y * nw.x;
  if (q >= P.npairs) { return; }
  let pr = P.mPairs + 4u * q;
  let fa = mt[pr]; let fb2 = mt[pr + 1u]; let e0 = mt[pr + 2u]; let e1 = mt[pr + 3u];
  let wa = mt[P.mFrame + 4u * fa + 1u]; let wb2 = mt[P.mFrame + 4u * fb2 + 1u];
  let oa = mt[P.mFrame + 4u * fa]; let ob = mt[P.mFrame + 4u * fb2];
  let r = li / 8u; let c = li % 8u;
  let wb = P.wb; let off = 2u * P.wb + 2u * P.nsh;
  var acc = ZERO;
  for (var t = e0; t < e1; t += 32u) {
    let m = min(32u, e1 - t);
    if (li < m) {
      let a = mt[P.mPairEnt + 2u * (t + li)]; let b = mt[P.mPairEnt + 2u * (t + li) + 1u];
      let pt = mt[P.mObs + 4u * a + 2u];
      let ba = a * P.strideJ; let bb = b * P.strideJ;
      var pa: array<vec2<f32>, 6>; var pbv: array<vec2<f32>, 6>; var I: array<vec2<f32>, 6>;
      for (var e = 0u; e < 6u; e++) { pa[e] = J[ba + off + e]; pbv[e] = J[bb + off + e]; I[e] = pout[pt * P.strideP + e]; }
      // V = H^-1 Jp_b^T (3 x 2)
      var V: array<vec2<f32>, 6>;
      for (var g = 0u; g < 2u; g++) {
        let x0 = pbv[3u * g]; let x1 = pbv[3u * g + 1u]; let x2 = pbv[3u * g + 2u];
        V[g] = dfAdd(dfAdd(dfMul(I[0], x0), dfMul(I[1], x1)), dfMul(I[2], x2));
        V[2u + g] = dfAdd(dfAdd(dfMul(I[1], x0), dfMul(I[3], x1)), dfMul(I[4], x2));
        V[4u + g] = dfAdd(dfAdd(dfMul(I[2], x0), dfMul(I[4], x1)), dfMul(I[5], x2));
      }
      for (var g = 0u; g < 2u; g++) {
        for (var h = 0u; h < 2u; h++) {
          sG[4u * li + 2u * g + h] = dfAdd(dfAdd(dfMul(pa[3u * g], V[h]), dfMul(pa[3u * g + 1u], V[2u + h])), dfMul(pa[3u * g + 2u], V[4u + h]));
        }
      }
      for (var e = 0u; e < 8u; e++) {
        sA[16u * li + e] = J[ba + e]; sA[16u * li + 8u + e] = J[ba + wb + e];
        sB[16u * li + e] = J[bb + e]; sB[16u * li + 8u + e] = J[bb + wb + e];
      }
    }
    workgroupBarrier();
    if (r < wa && c < wb2) {
      for (var i = 0u; i < m; i++) {
        let x0 = dfAdd(dfMul(sG[4u * i], sB[16u * i + c]), dfMul(sG[4u * i + 1u], sB[16u * i + 8u + c]));
        let x1 = dfAdd(dfMul(sG[4u * i + 2u], sB[16u * i + c]), dfMul(sG[4u * i + 3u], sB[16u * i + 8u + c]));
        acc = dfAdd(acc, dfAdd(dfMul(sA[16u * i + r], x0), dfMul(sA[16u * i + 8u + r], x1)));
      }
    }
    workgroupBarrier();
  }
  if (r < wa && c < wb2) {
    let n = P.n;
    if (fa == fb2) { S[(oa + r) * n + oa + c] = dfSub(S[(oa + r) * n + oa + c], acc); }
    else { S[(oa + r) * n + ob + c] = -acc; S[(ob + c) * n + oa + r] = -acc; }
  }
}

// Per variable point: y_p = H^-1 (b - sum Jp^T m), m = Jb y_b + Jsh y_sh; the candidate point
// x - scale y; partials |x|^2 and |dx|^2.
@compute @workgroup_size(64)
fn backPoint(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let j = gid.x + gid.y * nw.x * 64u;
  var xx = ZERO; var dd = ZERO;
  if (j < P.np) {
    let t0 = mt[P.mPtCsr + j]; let t1 = mt[P.mPtCsr + j + 1u];
    if (t0 != t1) {
      let po = j * P.strideP;
      var v: array<vec2<f32>, 3>;
      for (var h = 0u; h < 3u; h++) { v[h] = pout[po + 6u + h]; }
      let off = 2u * P.wb + 2u * P.nsh;
      for (var t = t0; t < t1; t++) {
        let k = mt[P.mPtObs + t]; let base = k * P.strideJ;
        let fi = mt[P.mObs + 4u * k];
        let fr = P.mFrame + 4u * fi; let boff = mt[fr]; let w = mt[fr + 1u];
        var m0 = ZERO; var m1 = ZERO;
        for (var c = 0u; c < w; c++) { let y = vecs[P.vY + boff + c]; m0 = dfFma(m0, J[base + c], y); m1 = dfFma(m1, J[base + P.wb + c], y); }
        for (var s = 0u; s < P.nsh; s++) {
          let y = vecs[P.vY + P.shOff + s];
          m0 = dfFma(m0, J[base + 2u * P.wb + s], y); m1 = dfFma(m1, J[base + 2u * P.wb + P.nsh + s], y);
        }
        for (var h = 0u; h < 3u; h++) { v[h] = dfSub(dfSub(v[h], dfMul(J[base + off + h], m0)), dfMul(J[base + off + 3u + h], m1)); }
      }
      let I0 = pout[po]; let I1 = pout[po + 1u]; let I2 = pout[po + 2u]; let I3 = pout[po + 3u]; let I4 = pout[po + 4u]; let I5 = pout[po + 5u];
      var y: array<vec2<f32>, 3>;
      y[0] = dfAdd(dfAdd(dfMul(I0, v[0]), dfMul(I1, v[1])), dfMul(I2, v[2]));
      y[1] = dfAdd(dfAdd(dfMul(I1, v[0]), dfMul(I3, v[1])), dfMul(I4, v[2]));
      y[2] = dfAdd(dfAdd(dfMul(I2, v[0]), dfMul(I4, v[1])), dfMul(I5, v[2]));
      for (var h = 0u; h < 3u; h++) {
        pout[po + 21u + h] = y[h];
        let x = pts[P.curPts + 3u * j + h];
        let dx = -dfMul(y[h], fdata[P.fScaleP + 3u * j + h]);
        pts[P.candPts + 3u * j + h] = dfAdd(x, dx);
        xx = dfFma(xx, x, x); dd = dfFma(dd, dx, dx);
      }
    }
  }
  reduce2(li, xx, dd);
  if (li == 0u) { let g = wg.x + wg.y * nw.x; part[P.partOff + 2u * g] = red[0]; part[P.partOff + 2u * g + 1u] = red2[0]; }
}

// Largest gradient entry over the variable points, per workgroup (f32).
@compute @workgroup_size(256)
fn gmaxKernel(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
              @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let j = gid.x + gid.y * nw.x * 256u;
  var m = 0.0;
  if (j < P.np && mt[P.mPtCsr + j] != mt[P.mPtCsr + j + 1u]) { m = pout[j * P.strideP + 27u].x; }
  red[li] = vec2<f32>(m, 0.0);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s /= 2u) {
    if (li < s) { red[li] = vec2<f32>(max(red[li].x, red[li + s].x), 0.0); }
    workgroupBarrier();
  }
  if (li == 0u) { part[P.partOff + wg.x + wg.y * nw.x] = red[0]; }
}

// Per observation: the model's decrease -m^T (r + m / 2) with m = J step = -(Jb y_b + Jsh y_sh +
// Jp y_p), and the candidate's cost.
@compute @workgroup_size(256)
fn modelKernel(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
               @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let k = gid.x + gid.y * nw.x * 256u;
  var model = ZERO; var cost = ZERO;
  if (k < P.no) {
    let base = k * P.strideJ;
    let o = P.mObs + 4u * k;
    let fi = mt[o]; let pi = mt[o + 2u]; let pv = (mt[o + 3u] & 1u) != 0u;
    let fr = P.mFrame + 4u * fi; let boff = mt[fr]; let w = mt[fr + 1u];
    var m0 = ZERO; var m1 = ZERO;
    for (var c = 0u; c < w; c++) { let y = vecs[P.vY + boff + c]; m0 = dfFma(m0, J[base + c], y); m1 = dfFma(m1, J[base + P.wb + c], y); }
    for (var s = 0u; s < P.nsh; s++) {
      let y = vecs[P.vY + P.shOff + s];
      m0 = dfFma(m0, J[base + 2u * P.wb + s], y); m1 = dfFma(m1, J[base + 2u * P.wb + P.nsh + s], y);
    }
    let pb = base + 2u * P.wb + 2u * P.nsh;
    if (pv) {
      for (var h = 0u; h < 3u; h++) {
        let y = pout[pi * P.strideP + 21u + h];
        m0 = dfFma(m0, J[pb + h], y); m1 = dfFma(m1, J[pb + 3u + h], y);
      }
    }
    m0 = -m0; m1 = -m1;
    model = -dfAdd(dfMul(m0, dfFma(J[pb + 6u], HALF, m0)), dfMul(m1, dfFma(J[pb + 7u], HALF, m1)));
    observe(k, true, false);
    cost = dfMul(HALF, RHO0);
  }
  reduce2(li, model, cost);
  if (li == 0u) { let g = wg.x + wg.y * nw.x; part[P.partOff + 2u * g] = red[0]; part[P.partOff + 2u * g + 1u] = red2[0]; }
}
`;
const compiled = new WeakMap();
/** Compiles the solver's pipelines (and the dense solver's) once per device. */
export function prepareBundleGpu(device) {
    let ready = compiled.get(device);
    if (!ready) {
        ready = (async () => {
            const dense = await prepareDenseSolver(device);
            void dense;
            const module = device.createShaderModule({ code: WGSL });
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter((m) => m.type === "error");
            if (errors.length)
                throw new Error(`WGSL (bundle adjustment): ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
            const bgl = device.createBindGroupLayout({
                entries: [
                    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
                    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                    ...[2, 3, 4, 5, 6, 7, 8].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } })),
                ],
            });
            const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
            const names = { obs: "obsKernel", point: "pointKernel", frame: "frameKernel", shared: "sharedKernel", pair: "pairKernel", back: "backPoint", model: "modelKernel", gmax: "gmaxKernel" };
            const check = await checkFloatPairs(device);
            const constants = { PROD: check.prod[0] ? 0 : 1 };
            const keys = Object.keys(names);
            const list = await Promise.all(keys.map((k) => device.createComputePipelineAsync({ layout, compute: { module, entryPoint: names[k], constants } })));
            return Object.assign(Object.fromEntries(keys.map((k, i) => [k, list[i]])), { bgl });
        })();
        ready.catch(() => compiled.delete(device));
        compiled.set(device, ready);
    }
    return ready;
}
/** Why the GPU solver cannot take a problem, or null if it can. */
export function bundleGpuUnsupported(p) {
    if (p.loss !== Loss.Trivial && p.loss !== Loss.Huber)
        return `loss ${p.loss}`;
    for (const m of p.cameraModel)
        if (m < 0 || m > 3)
            return `camera model ${m}`;
    return null;
}
/** f64 to double-float. */
function df(out, i, v) {
    const hi = Math.fround(v);
    out[2 * i] = hi;
    out[2 * i + 1] = Math.fround(v - hi);
}
/**
 * The GPU's view of a problem: observations with a variable block, grouped by frame and by
 * variable point; frame blocks and shared camera columns; pairs of blocks sharing points.
 */
export function bundleGpuStructure(p) {
    const L = bundleLayout(p);
    const nf = p.frameMode.length, nc = p.cameraModel.length, np = p.pointConstant.length;
    const obs = [];
    for (let k = 0; k < p.obsPoint.length; k++)
        if (L.included[k])
            obs.push(k);
    const no = obs.length;
    // Cameras used by one frame only are exclusive (their columns join the frame's block).
    const camFrames = new Map();
    for (const k of obs) {
        const c = p.obsCamera[k];
        if (!camFrames.has(c))
            camFrames.set(c, new Set());
        camFrames.get(c).add(p.obsFrame[k]);
    }
    const exclusive = new Int32Array(nc).fill(-1);
    for (const [c, fs] of camFrames)
        if (fs.size === 1 && L.cameraCols[c].length)
            exclusive[c] = [...fs][0];
    const frameCam = new Int32Array(nf).fill(-1);
    for (let c = 0; c < nc; c++)
        if (exclusive[c] >= 0)
            frameCam[exclusive[c]] = c;
    // Blocks.
    const frameCols = [];
    const frameInfo = new Uint32Array(4 * nf);
    let n = 0, wb = 0;
    for (let f = 0; f < nf; f++) {
        const cols = [...L.frameCols[f]];
        if (frameCam[f] >= 0)
            for (const i of L.cameraCols[frameCam[f]])
                cols.push(8 + i);
        if (cols.length > 8)
            return { error: `frame block of ${cols.length} columns` };
        frameCols.push(cols);
        frameInfo[4 * f] = n;
        frameInfo[4 * f + 1] = cols.length;
        n += cols.length;
        wb = Math.max(wb, cols.length);
    }
    const shOff = n;
    const camInfo = new Uint32Array(4 * nc), camCols = new Uint32Array(8 * nc).fill(0xffffffff);
    let nsh = 0;
    for (let c = 0; c < nc; c++) {
        camInfo[4 * c] = p.cameraModel[c];
        camInfo[4 * c + 1] = p.cameraOffset[c];
        camInfo[4 * c + 2] = p.cameraOffset[c + 1] - p.cameraOffset[c];
        camInfo[4 * c + 3] = 0xffffffff;
        if (exclusive[c] < 0 && L.cameraCols[c].length && camFrames.has(c)) {
            camInfo[4 * c + 3] = nsh;
            for (const i of L.cameraCols[c])
                camCols[8 * c + i] = nsh++;
        }
    }
    if (nsh > 4)
        return { error: `${nsh} shared camera columns` };
    n += nsh;
    // Observations (GPU order: as included), by frame and by variable point.
    const obsMeta = new Uint32Array(4 * no);
    const frStart = new Uint32Array(nf + 1), ptStart = new Uint32Array(np + 1);
    obs.forEach((k, i) => {
        const pv = p.pointConstant[p.obsPoint[k]] ? 0 : 1;
        obsMeta.set([p.obsFrame[k], p.obsCamera[k], p.obsPoint[k], pv], 4 * i);
        frStart[p.obsFrame[k] + 1]++;
        if (pv)
            ptStart[p.obsPoint[k] + 1]++;
    });
    for (let f = 0; f < nf; f++)
        frStart[f + 1] += frStart[f];
    for (let j = 0; j < np; j++)
        ptStart[j + 1] += ptStart[j];
    const frObs = new Uint32Array(no), ptObs = new Uint32Array(ptStart[np]);
    {
        const fill = frStart.slice(0, nf), pfill = ptStart.slice(0, np);
        obs.forEach((k, i) => { frObs[fill[p.obsFrame[k]]++] = i; if (p.pointConstant[p.obsPoint[k]] === 0)
            ptObs[pfill[p.obsPoint[k]]++] = i; });
    }
    for (let f = 0; f < nf; f++) {
        frameInfo[4 * f + 2] = frStart[f];
        frameInfo[4 * f + 3] = frStart[f + 1];
    }
    // Pairs of blocks (bi <= bj) through each variable point's observations in framed blocks.
    const pairMap = new Map();
    for (let j = 0; j < np; j++) {
        const list = [];
        for (let t = ptStart[j]; t < ptStart[j + 1]; t++)
            if (frameInfo[4 * obsMeta[4 * ptObs[t]] + 1] > 0)
                list.push(ptObs[t]);
        for (let a = 0; a < list.length; a++)
            for (let b = a; b < list.length; b++) {
                let ka = list[a], kb = list[b], fa = obsMeta[4 * ka], fb = obsMeta[4 * kb];
                if (fa > fb) {
                    [ka, kb] = [kb, ka];
                    [fa, fb] = [fb, fa];
                }
                const key = fa * nf + fb;
                let v = pairMap.get(key);
                if (!v)
                    pairMap.set(key, (v = []));
                v.push(ka, kb);
                // A point seen twice in one frame (GLOMAP's tracks allow it): the diagonal block takes
                // both orders of the pair, as the pair kernel sums one order per entry.
                if (fa === fb && ka !== kb)
                    v.push(kb, ka);
            }
    }
    const npairs = pairMap.size;
    let entries = 0;
    for (const v of pairMap.values())
        entries += v.length / 2;
    const pairs = new Uint32Array(4 * npairs), pairEnt = new Uint32Array(2 * entries);
    {
        let q = 0, e = 0;
        for (const [key, v] of [...pairMap.entries()].sort((x, y) => x[0] - y[0])) {
            pairs.set([Math.floor(key / nf), key % nf, e, e + v.length / 2], 4 * q++);
            pairEnt.set(v, 2 * e);
            e += v.length / 2;
        }
    }
    // Meta buffer: obs, cameras, camera columns, frames, frame columns, point CSR, point obs, pairs, pair entries, frame obs.
    const parts = [obsMeta, camInfo, camCols, frameInfo, (() => { const a = new Uint32Array(8 * nf).fill(255); frameCols.forEach((c, f) => a.set(c, 8 * f)); return a; })(),
        ptStart, ptObs, pairs, pairEnt, frObs];
    const offsets = [];
    let total = 0;
    for (const a of parts) {
        offsets.push(total);
        total += a.length;
    }
    const meta = new Uint32Array(Math.max(4, total));
    parts.forEach((a, i) => meta.set(a, offsets[i]));
    return { L, obs, no, n, nsh, shOff, wb, frameCols, frameCam, meta, offsets, npairs, entries, frStart, ptStart };
}
/** The solver of solveBundleCpu with its heavy stages on `device`; writes the solution into `p`. */
export async function solveBundleGpu(p, device, o = {}) {
    const t0 = performance.now();
    const why = bundleGpuUnsupported(p);
    if (why)
        throw new Error(`unsupported: ${why}`);
    const st = bundleGpuStructure(p);
    if ("error" in st)
        throw new Error(`unsupported: ${st.error}`);
    const { L, obs, no, n, nsh, shOff, frameCols, meta, offsets, npairs } = st;
    const wb = Math.max(1, st.wb);
    const nf = p.frameMode.length, np = p.pointConstant.length, nparams = p.cameraParams.length;
    o.log?.(`GPU bundle adjustment: ${nf} frames, ${np} points, ${no} observations, reduced system ${n} (${nsh} shared), ${npairs} block pairs, ${st.entries} coupling terms; structure ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    // Residuals of all-constant blocks: their cost never changes.
    let fixedCost = 0;
    {
        const r = [0, 0], rho = [0, 0, 0];
        for (let k = 0; k < p.obsPoint.length; k++) {
            if (L.included[k])
                continue;
            observe(p, k, p.frames, p.cameraParams, p.points, r);
            lossRho(p.loss, p.lossScale, r[0] * r[0] + r[1] * r[1], rho);
            fixedCost += 0.5 * rho[0];
        }
    }
    const strideJ = 2 * wb + 2 * nsh + 6 + 2 + 2 + 2 * nsh, strideP = 28;
    const nfp = nsh * nsh + 3 * nsh;
    // fdata: xy (2 per obs), frame M|t current and candidate (12 each), cameras current and
    // candidate, scaleP (3 np), scaleC (n), diagP (3 np), diagC (n).
    const fo = { xy: 0, mt: 2 * no, mtC: 2 * no + 12 * nf, cam: 2 * no + 24 * nf, camC: 2 * no + 24 * nf + nparams };
    const fScaleP = fo.camC + nparams, fScaleC = fScaleP + 3 * np, fDiagP = fScaleC + n, fDiagC = fDiagP + 3 * np, fLen = fDiagC + n;
    const fdata = new Float32Array(2 * fLen);
    obs.forEach((k, i) => { df(fdata, fo.xy + 2 * i, p.obsXy[2 * k]); df(fdata, fo.xy + 2 * i + 1, p.obsXy[2 * k + 1]); });
    // Vectors: b (n), gradient (n), y (n), scratch (2n).
    const vB = 0, vG = n, vY = 2 * n, vRR = 3 * n, vD = 4 * n;
    const wgObs = Math.ceil(no / 256), wgPts = Math.ceil(np / 64);
    // Partials: per-workgroup sums from 0, the frames' shared-column sums from fpOff.
    const fpOff = Math.max(2 * wgObs, 2 * wgPts, Math.ceil(np / 256)) + 16;
    const partLen = fpOff + nf * nfp + 16;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const made = [];
    const buf = (bytes, data) => {
        const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage });
        if (data)
            device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
        made.push(b);
        return b;
    };
    const ptsInit = new Float32Array(2 * 6 * np);
    for (let i = 0; i < 3 * np; i++)
        df(ptsInit, i, p.points[i]);
    const B = {
        params: device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        meta: buf(4 * meta.length, meta), fdata: buf(4 * fdata.length, fdata), pts: buf(4 * ptsInit.length, ptsInit),
        J: buf(8 * strideJ * no), pout: buf(8 * strideP * np), S: buf(8 * Math.max(1, n * n)), vecs: buf(8 * 5 * Math.max(1, n)), part: buf(8 * partLen),
    };
    made.push(B.params);
    const pipes = await prepareBundleGpu(device);
    const bg = device.createBindGroup({
        layout: pipes.bgl,
        entries: [B.params, B.meta, B.fdata, B.pts, B.J, B.pout, B.S, B.vecs, B.part].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const dense = n > 0 ? await createDenseSolver(device, n, B.S, B.vecs, { rhs: vB, y: vY, rr: vRR, d: vD }, o.refine ?? 1) : null;
    // Parameters.
    const params = new ArrayBuffer(256), pu = new Uint32Array(params), pf = new Float32Array(params);
    let cur = 0;
    const setParams = (flags, invRadius, partOff = 0) => {
        pu.set([no, np, nf, n, nsh, shOff, wb, strideJ, strideP, p.loss, flags, npairs, 3 * np * cur, 3 * np * (1 - cur), partOff, nfp]);
        pu.set(offsets.slice(0, 10).concat([fpOff, 0]), 16);
        pu.set([fo.xy, fo.mt, fo.mtC, fo.cam, fo.camC, fScaleP, fScaleC, fDiagP, fDiagC, vB, vG, vY], 28);
        const a = p.lossScale, b = a * a;
        const v = new Float32Array(2);
        df(v, 0, a);
        pf[40] = v[0];
        pf[41] = v[1];
        df(v, 0, b);
        pf[42] = v[0];
        pf[43] = v[1];
        df(v, 0, invRadius);
        pf[44] = v[0];
        pf[45] = v[1];
        pf[46] = p.minDiagonal;
        pf[47] = Math.min(p.maxDiagonal, 3e38);
        device.queue.writeBuffer(B.params, 0, params);
    };
    // pu offsets 16..27: mObs, mCam, mCamCols, mFrame, mFrameCols, mPtCsr, mPtObs, mPairs, mPairEnt, mFrObs, pad, pad.
    const dispatch1 = (count, per) => {
        const g = Math.ceil(count / per);
        return g <= 65535 ? [Math.max(1, g), 1] : [65535, Math.ceil(g / 65535)];
    };
    const pass = (enc, steps) => {
        const ps = enc.beginComputePass();
        for (const [pl, [x, y]] of steps) {
            ps.setPipeline(pl);
            ps.setBindGroup(0, bg);
            ps.dispatchWorkgroups(x, y);
        }
        ps.end();
    };
    const read = async (enc, src, offset, bytes) => {
        const rb = device.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        enc.copyBufferToBuffer(src, offset, rb, 0, bytes);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(rb.getMappedRange().slice(0, bytes));
        rb.unmap();
        rb.destroy();
        return out;
    };
    const dfSum = (a, count, stride = 1, at = 0) => {
        let s = 0;
        for (let g = 0; g < count; g++)
            s += a[2 * (stride * g + at)] + a[2 * (stride * g + at) + 1];
        return s;
    };
    // Frame and camera state on the CPU (f64), uploaded as M|t and parameters in double-float.
    let frames = p.frames.slice(), cams = p.cameraParams.slice();
    const upload = (fr, cm, candidate) => {
        const a = new Float32Array(2 * 12 * nf), M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
        for (let f = 0; f < nf; f++) {
            quaternionMatrix(fr, 7 * f, M);
            for (let e = 0; e < 9; e++)
                df(a, 12 * f + e, M[e]);
            for (let e = 0; e < 3; e++)
                df(a, 12 * f + 9 + e, fr[7 * f + 4 + e]);
        }
        device.queue.writeBuffer(B.fdata, 8 * (candidate ? fo.mtC : fo.mt), a);
        const c = new Float32Array(2 * nparams);
        for (let i = 0; i < nparams; i++)
            df(c, i, cm[i]);
        device.queue.writeBuffer(B.fdata, 8 * (candidate ? fo.camC : fo.cam), c);
    };
    upload(frames, cams, false);
    const obsD = dispatch1(no, 256), ptD = dispatch1(np, 64), gmD = dispatch1(np, 256), frD = [Math.min(nf, 65535), Math.ceil(nf / 65535)];
    const pairD = npairs ? [Math.min(npairs, 65535), Math.ceil(npairs / 65535)] : [0, 0];
    let tEval = 0, tAsm = 0, tSolve = 0;
    // Iteration zero: raw Jacobian column norms for the Jacobi scaling, and the cost.
    let te = performance.now();
    setParams(1 | (p.jacobiScaling ? 4 : 0), 0);
    let enc = device.createCommandEncoder();
    pass(enc, [[pipes.obs, obsD], [pipes.point, ptD], [pipes.frame, frD], ...(nsh ? [[pipes.shared, [1, 1]]] : [])]);
    const costParts = await read(enc, B.part, 0, 8 * obsD[0] * obsD[1]);
    let cost = dfSum(costParts, obsD[0] * obsD[1]);
    const initialCost = cost + fixedCost;
    // The points' scaling is set on the GPU; the reduced columns' here, in f64.
    const scaleC = new Float64Array(n).fill(1);
    if (p.jacobiScaling && n) {
        const cc = await read(device.createCommandEncoder(), B.vecs, 8 * vG, 8 * n);
        for (let i = 0; i < n; i++)
            scaleC[i] = 1 / (1 + Math.sqrt(cc[2 * i] + cc[2 * i + 1]));
    }
    if (n) {
        const a = new Float32Array(2 * n);
        for (let i = 0; i < n; i++)
            df(a, i, scaleC[i]);
        device.queue.writeBuffer(B.fdata, 8 * fScaleC, a);
    }
    tEval += performance.now() - te;
    // Reduced-system columns: per frame block (frame tangent, exclusive camera), then shared.
    const colsOf = (f) => frameCols[f];
    const frameOff = Array.from({ length: nf }, (_, f) => meta[offsets[3] + 4 * f]);
    const camShared = [];
    for (let c = 0; c < p.cameraModel.length; c++)
        for (let i = 0; i < 8; i++) {
            const col = meta[offsets[2] + 8 * c + i];
            if (col !== 0xffffffff)
                camShared.push({ c, i, col: shOff + col });
        }
    // Ceres' Plus for frames and cameras from a reduced-system delta (tangent, unscaled).
    const plusFC = (delta, outF, outC) => {
        outF.set(frames);
        outC.set(cams);
        for (let f = 0; f < nf; f++) {
            const cols = colsOf(f);
            if (!cols.length)
                continue;
            const d = [0, 0, 0, 0, 0, 0];
            cols.forEach((code, t) => {
                const v = delta[frameOff[f] + t];
                if (code < 6)
                    d[code] = v;
                else {
                    const c = st.frameCam[f];
                    outC[p.cameraOffset[c] + code - 8] = cams[p.cameraOffset[c] + code - 8] + v;
                }
            });
            if (p.frameMode[f] === FrameMode.Variable)
                quaternionPlus(frames, 7 * f, d[0], d[1], d[2], outF, 7 * f);
            for (let e = 0; e < 3; e++)
                outF[7 * f + 4 + e] = frames[7 * f + 4 + e] + d[3 + e];
        }
        for (const { c, i, col } of camShared)
            outC[p.cameraOffset[c] + i] = cams[p.cameraOffset[c] + i] + delta[col];
    };
    // Ambient norms over variable frame and camera blocks.
    const fcNorms = (f2, c2) => {
        let xx = 0, dd = 0, dmax = 0;
        const add = (a, b) => { xx += a * a; dd += (a - b) ** 2; dmax = Math.max(dmax, Math.abs(a - b)); };
        for (let f = 0; f < nf; f++)
            if (L.frameCols[f].length)
                for (let e = 0; e < 7; e++)
                    add(frames[7 * f + e], f2[7 * f + e]);
        for (let c = 0; c < p.cameraModel.length; c++)
            if (L.cameraCols[c].length)
                for (let i = p.cameraOffset[c]; i < p.cameraOffset[c + 1]; i++)
                    add(cams[i], c2[i]);
        return { xx, dd, dmax };
    };
    let radius = p.initialRadius, decreaseFactor = 2, reuseDiagonal = false;
    let iterations = 0, successful = 1, invalid = 0, oneSuccess = false, lastSuccessful = true, newState = true;
    let termination = Termination.NoConvergence, message = "maximum iterations";
    let gMax = 0;
    const nfC = new Float64Array(frames.length), ncC = new Float64Array(cams.length);
    for (;;) {
        // Assembly and solve at x (Jacobians refreshed after a successful step); the gradient for Ceres' test.
        const ta = performance.now();
        setParams(reuseDiagonal ? 0 : 2, 1 / radius);
        enc = device.createCommandEncoder();
        if (n)
            enc.clearBuffer(B.S);
        const steps = [];
        if (newState)
            steps.push([pipes.obs, obsD]);
        steps.push([pipes.point, ptD], [pipes.frame, frD]);
        if (nsh)
            steps.push([pipes.shared, [1, 1]]);
        if (npairs)
            steps.push([pipes.pair, pairD]);
        if (newState)
            steps.push([pipes.gmax, gmD]);
        pass(enc, steps);
        if (dense)
            dense.encode(enc);
        // Read y and the gradient (2n), the solver's flag, and the points' gradient maxima when the state is new.
        const yg = n ? device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
        if (yg) {
            enc.copyBufferToBuffer(B.vecs, 8 * vY, yg, 0, 8 * n);
            enc.copyBufferToBuffer(B.vecs, 8 * vG, yg, 8 * n, 8 * n);
        }
        const fl = dense ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
        if (fl && dense)
            enc.copyBufferToBuffer(dense.info, 0, fl, 0, 16);
        const gp = newState ? device.createBuffer({ size: Math.max(16, 8 * gmD[0] * gmD[1]), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
        if (gp)
            enc.copyBufferToBuffer(B.part, 0, gp, 0, 8 * gmD[0] * gmD[1]);
        device.queue.submit([enc.finish()]);
        await Promise.all([yg?.mapAsync(GPUMapMode.READ), fl?.mapAsync(GPUMapMode.READ), gp?.mapAsync(GPUMapMode.READ)]);
        const ygv = yg ? new Float32Array(yg.getMappedRange().slice(0)) : new Float32Array(0);
        const failed = fl ? new Uint32Array(fl.getMappedRange().slice(0))[0] !== 0 : false;
        if (gp) {
            const a = new Float32Array(gp.getMappedRange());
            let m = 0;
            for (let g = 0; g < gmD[0] * gmD[1]; g++)
                m = Math.max(m, a[2 * g]);
            gp.unmap();
            gp.destroy();
            // Frames and cameras: |x - Plus(x, -g)|.
            const g = new Float64Array(n);
            for (let i = 0; i < n; i++)
                g[i] = -(ygv[2 * n + 2 * i] + ygv[2 * n + 2 * i + 1]);
            plusFC(g, nfC, ncC);
            gMax = Math.max(m, fcNorms(nfC, ncC).dmax);
        }
        yg?.unmap();
        yg?.destroy();
        fl?.unmap();
        fl?.destroy();
        tAsm += performance.now() - ta;
        newState = false;
        // Ceres' checks after the previous iteration (iteration zero included).
        if (iterations >= p.maxIterations) {
            termination = Termination.NoConvergence;
            message = "maximum iterations";
            break;
        }
        if (lastSuccessful && gMax <= p.gradientTolerance) {
            termination = Termination.Convergence;
            message = `gradient tolerance (${gMax.toExponential(3)})`;
            break;
        }
        if (radius < p.minRadius) {
            termination = Termination.Convergence;
            message = "minimum trust region radius";
            break;
        }
        iterations++;
        // Candidate frames and cameras on the CPU, points, model decrease and cost on the GPU.
        const ts = performance.now();
        const yC = new Float64Array(n), deltaC = new Float64Array(n);
        let finite = !failed;
        for (let i = 0; i < n; i++) {
            yC[i] = ygv[2 * i] + ygv[2 * i + 1];
            deltaC[i] = -yC[i] * scaleC[i];
            finite &&= Number.isFinite(yC[i]);
        }
        let model = NaN, candCost = NaN, ptsNorm = { xx: 0, dd: 0 };
        if (finite) {
            plusFC(deltaC, nfC, ncC);
            upload(nfC, ncC, true);
            enc = device.createCommandEncoder();
            setParams(0, 1 / radius, 0);
            pass(enc, [[pipes.back, ptD]]);
            const back = await read(enc, B.part, 0, 16 * ptD[0] * ptD[1]);
            ptsNorm = { xx: dfSum(back, ptD[0] * ptD[1], 2, 0), dd: dfSum(back, ptD[0] * ptD[1], 2, 1) };
            enc = device.createCommandEncoder();
            setParams(0, 1 / radius, 0);
            pass(enc, [[pipes.model, obsD]]);
            const mc = await read(enc, B.part, 0, 16 * obsD[0] * obsD[1]);
            model = dfSum(mc, obsD[0] * obsD[1], 2, 0);
            candCost = dfSum(mc, obsD[0] * obsD[1], 2, 1);
            finite = Number.isFinite(model) && ptsNorm.dd === ptsNorm.dd;
        }
        tSolve += performance.now() - ts;
        if (!finite || !(model > 0)) {
            if (++invalid >= p.maxInvalidSteps) {
                termination = Termination.Failure;
                message = "too many consecutive invalid steps";
                break;
            }
            radius /= decreaseFactor;
            decreaseFactor *= 2;
            reuseDiagonal = true;
            lastSuccessful = false;
            o.log?.(`bundle ${iterations}: invalid step (model ${model}), radius ${radius.toExponential(2)}`);
            continue;
        }
        invalid = 0;
        if (!Number.isFinite(candCost))
            candCost = Number.MAX_VALUE;
        if (oneSuccess) {
            const fc = fcNorms(nfC, ncC);
            const xNorm = Math.sqrt(fc.xx + ptsNorm.xx), dNorm = Math.sqrt(fc.dd + ptsNorm.dd);
            if (dNorm <= p.parameterTolerance * (xNorm + p.parameterTolerance)) {
                termination = Termination.Convergence;
                message = "parameter tolerance";
                break;
            }
        }
        if (Math.abs(cost - candCost) <= p.functionTolerance * cost) {
            termination = Termination.Convergence;
            message = "function tolerance";
            break;
        }
        const quality = candCost >= Number.MAX_VALUE ? -Number.MAX_VALUE : (cost - candCost) / model;
        if (quality > p.minRelativeDecrease) {
            frames = nfC.slice();
            cams = ncC.slice();
            cur = 1 - cur;
            upload(frames, cams, false);
            cost = candCost;
            successful++;
            oneSuccess = true;
            lastSuccessful = true;
            newState = true;
            radius = Math.min(p.maxRadius, radius / Math.max(1 / 3, 1 - (2 * quality - 1) ** 3));
            decreaseFactor = 2;
            reuseDiagonal = false;
        }
        else {
            lastSuccessful = false;
            radius /= decreaseFactor;
            decreaseFactor *= 2;
            reuseDiagonal = true;
        }
        o.log?.(`bundle ${iterations}: cost ${(cost + fixedCost).toExponential(9)}, candidate ${(candCost + fixedCost).toExponential(9)}, ratio ${quality.toExponential(3)}, radius ${radius.toExponential(3)}`);
    }
    te = performance.now();
    // The solution: frames and cameras from the CPU, points from the GPU.
    enc = device.createCommandEncoder();
    const pv = await read(enc, B.pts, 8 * 3 * np * cur, 8 * 3 * np);
    for (let j = 0; j < np; j++)
        if (!p.pointConstant[j])
            for (let h = 0; h < 3; h++)
                p.points[3 * j + h] = pv[2 * (3 * j + h)] + pv[2 * (3 * j + h) + 1];
    p.frames.set(frames);
    p.cameraParams.set(cams);
    tEval += performance.now() - te;
    dense?.destroy();
    made.forEach((b) => b.destroy());
    return {
        termination, message, initialCost, finalCost: cost + fixedCost, iterations, successful, residuals: 2 * no,
        seconds: { total: (performance.now() - t0) / 1000, evaluate: tEval / 1000, assemble: tAsm / 1000, solve: tSolve / 1000 }, gpu: true,
    };
}
//# sourceMappingURL=bundle-adjustment-gpu.js.map