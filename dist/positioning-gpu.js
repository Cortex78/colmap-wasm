// Global positioning on WebGPU: the steps of solvePositioningCpu (src/positioning.ts) with the
// per-observation, per-point, per-centre and per-centre-pair work in compute shaders (single
// precision) and the dense centre system factorised in double-float on the GPU (src/centre-solve-gpu.ts),
// in the same submission as the assembly; the CPU factorisation in f64 is the fallback.
// Specification: docs/gpu-positioning.md.
import { centrePenalty, createCentreSolver, prepareCentreSolver, translationWeights } from "./centre-solve-gpu.js";
import { centreMatrixF64, centreErrors, choleskyLower, refineReference, solveLower } from "./centre-reference.js";
import { armijo } from "./positioning.js";
const WGSL = /* wgsl */ `
struct Params {
  nc: u32, np: u32, no: u32, npairs: u32,
  fixedScale: i32, offPts: u32, offScales: u32, nState: u32,
  lossA: f32, lossB: f32, lb: f32, invRadius: f32,
  alpha: f32, evalAlpha: f32, pad1: f32, pad2: f32,   // alpha: update; evalAlpha: evalCost
};
@group(0) @binding(0) var<uniform> P: Params;

override MODE: u32 = 0u;   // 0: column norms -> sigma, 1: scaled norms -> LM diagonal, 2: assemble
override WRITE: u32 = 0u;  // evalCost / update: write the state

// Offsets in the scal buffer: sigma (centres, points, scales), then the LM diagonal.
fn SIGC() -> u32 { return 0u; }
fn SIGX() -> u32 { return P.nc; }
fn SIGS() -> u32 { return P.nc + P.np; }
fn DIAGC() -> u32 { return P.nc + P.np + P.no; }
fn DIAGX() -> u32 { return 2u * P.nc + P.np + P.no; }
fn DIAGS() -> u32 { return 2u * P.nc + 2u * P.np + P.no; }

fn stateV3(o: u32) -> vec3<f32> { return vec3<f32>(state[o], state[o + 1u], state[o + 2u]); }
fn stepV3(o: u32) -> vec3<f32> { return vec3<f32>(stepBuf[o], stepBuf[o + 1u], stepBuf[o + 2u]); }
fn clampDiag(v: f32) -> f32 { return clamp(v, 1e-6, 1e32); }

// Symmetric 3x3 helpers on 9-element row-major arrays.
fn outer(u: vec3<f32>) -> mat3x3<f32> { return mat3x3<f32>(u * u.x, u * u.y, u * u.z); }
fn eye() -> mat3x3<f32> { return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); }

@group(1) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(1) var<storage, read_write> stepBuf: array<f32>;
@group(1) @binding(2) var<storage, read_write> obsIdx: array<vec2<u32>>;
@group(1) @binding(3) var<storage, read_write> obsDir: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> obsState: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> scal: array<f32>;
@group(1) @binding(6) var<storage, read_write> aux: array<vec4<f32>>;
@group(1) @binding(7) var<storage, read_write> partials: array<vec4<f32>>;

@group(2) @binding(0) var<storage, read_write> csr: array<u32>;        // starts (n + 1), then observation ids
@group(2) @binding(1) var<storage, read_write> pointData: array<f32>;  // per point: A^-1 (9), g_X (3)
@group(2) @binding(2) var<storage, read_write> camOut: array<f32>;     // per centre: C (9), g_c (3)
@group(2) @binding(3) var<storage, read_write> sMat: array<f32>;       // dense centre system, n x n
@group(2) @binding(4) var<storage, read_write> yc: array<f32>;         // centre solution (3 per centre)

var<workgroup> red: array<vec4<f32>, 256>;

fn reduce4(li: u32, v: vec4<f32>, size: u32) -> vec4<f32> {
  red[li] = v;
  workgroupBarrier();
  var s = size / 2u;
  loop {
    if (s == 0u) { break; }
    if (li < s) { red[li] = red[li] + red[li + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  return red[0];
}

fn obsCentre(k: u32) -> vec3<f32> { let i = obsIdx[k].x; return stateV3(4u * i) + P.evalAlpha * stepV3(4u * i); }
fn obsPoint(k: u32) -> vec3<f32> { let j = obsIdx[k].y; return stateV3(P.offPts + 4u * j) + P.evalAlpha * stepV3(P.offPts + 4u * j); }
fn obsScale(k: u32) -> f32 {
  let s = state[P.offScales + k] + P.evalAlpha * stepBuf[P.offScales + k];
  return select(max(s, P.lb), s, i32(k) == P.fixedScale);
}

// Cost at state + evalAlpha * step (scales projected onto the bound); WRITE also keeps r and the robust weight.
@compute @workgroup_size(256)
fn evalCost(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let k = gid.x;
  var cost = 0.0;
  var slope = 0.0;
  if (k < P.no) {
    let d = obsDir[k];
    let s = obsScale(k);
    let u = obsPoint(k) - obsCentre(k);
    let r = d.xyz - s * u;
    let z = dot(r, r);
    let inlier = z <= P.lossB;
    let q = d.w * select(P.lossA / sqrt(z), 1.0, inlier);
    cost = d.w * select(2.0 * P.lossA * sqrt(z) - P.lossB, z, inlier);
    // Slope of the cost along the step at this point (Ceres' cubic line search uses it).
    let ij = obsIdx[k];
    let dcdx = stepV3(4u * ij.x) - stepV3(P.offPts + 4u * ij.y);
    slope = q * (s * dot(r, dcdx) - dot(u, r) * stepBuf[P.offScales + k]);
    if (WRITE == 1u) { obsState[k] = vec4<f32>(r, q); }
  }
  let t = reduce4(li, vec4<f32>(cost, slope, 0.0, 0.0), 256u);
  if (li == 0u) { partials[wid.x] = t; }
}

// Per observation: scale column norms (MODE 0, 1) or the scale elimination terms (MODE 2):
// aux[2k] = (u, alpha = q s^2), aux[2k + 1] = (g, b_s, h_c factor, h_X factor).
@compute @workgroup_size(256)
fn obsKernel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= P.no) { return; }
  let ij = obsIdx[k];
  let u = stateV3(P.offPts + 4u * ij.y) - stateV3(4u * ij.x);
  let os = obsState[k];
  let q = os.w;
  let s = state[P.offScales + k];
  let isFree = i32(k) != P.fixedScale;
  let uu = dot(u, u);
  if (MODE == 0u) {
    scal[SIGS() + k] = select(1.0, 1.0 / (1.0 + sqrt(q * uu)), isFree);
  } else if (MODE == 1u) {
    let ss = scal[SIGS() + k];
    scal[DIAGS() + k] = clampDiag(ss * ss * q * uu);
  } else {
    let sc = scal[SIGC() + ij.x];
    let sx = scal[SIGX() + ij.y];
    let ss = scal[SIGS() + k];
    var g = 0.0;
    if (isFree) { g = 1.0 / (q * ss * ss * uu + scal[DIAGS() + k] * P.invRadius); }
    aux[2u * k] = vec4<f32>(u, q * s * s);
    aux[2u * k + 1u] = vec4<f32>(g, -q * ss * dot(u, os.xyz), -q * s * sc * ss, q * s * sx * ss);
  }
}

// B_k: the centre-point block of observation k after its scale is eliminated.
fn blockB(k: u32) -> mat3x3<f32> {
  let a0 = aux[2u * k];
  let a1 = aux[2u * k + 1u];
  let ij = obsIdx[k];
  let sc = scal[SIGC() + ij.x];
  let sx = scal[SIGX() + ij.y];
  return eye() * (-a0.w * sc * sx) - outer(a0.xyz) * (a1.x * a1.z * a1.w);
}

fn ainv(j: u32) -> mat3x3<f32> {
  let o = 12u * j;
  return mat3x3<f32>(
    vec3<f32>(pointData[o], pointData[o + 3u], pointData[o + 6u]),
    vec3<f32>(pointData[o + 1u], pointData[o + 4u], pointData[o + 7u]),
    vec3<f32>(pointData[o + 2u], pointData[o + 5u], pointData[o + 8u]));
}

// Per point (csr = points): column norms, LM diagonal, or A_j^-1 and g_X_j (MODE 2).
@compute @workgroup_size(64)
fn pointKernel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= P.np) { return; }
  let base = P.np + 1u;
  var sumA = 0.0;
  var A = mat3x3<f32>();
  var gX = vec3<f32>();
  let sx = scal[SIGX() + j];
  for (var t = csr[j]; t < csr[j + 1u]; t++) {
    let k = csr[base + t];
    if (MODE < 2u) {
      let s = state[P.offScales + k];
      sumA += obsState[k].w * s * s;
    } else {
      let a0 = aux[2u * k];
      let a1 = aux[2u * k + 1u];
      let os = obsState[k];
      let s = state[P.offScales + k];
      A = A + eye() * (a0.w * sx * sx) - outer(a0.xyz) * (a1.x * a1.w * a1.w);
      gX = gX - os.xyz * (os.w * s * sx) - a0.xyz * (a1.x * a1.w * a1.y);
    }
  }
  if (MODE == 0u) { scal[SIGX() + j] = 1.0 / (1.0 + sqrt(sumA)); return; }
  if (MODE == 1u) { scal[DIAGX() + j] = clampDiag(sx * sx * sumA); return; }
  let dmp = scal[DIAGX() + j] * P.invRadius;
  let a00 = A[0][0] + dmp; let a01 = A[1][0]; let a02 = A[2][0];
  let a11 = A[1][1] + dmp; let a12 = A[2][1]; let a22 = A[2][2] + dmp;
  let c00 = a11 * a22 - a12 * a12; let c01 = a02 * a12 - a01 * a22; let c02 = a01 * a12 - a02 * a11;
  let det = a00 * c00 + a01 * c01 + a02 * c02;
  let c11 = a00 * a22 - a02 * a02; let c12 = a01 * a02 - a00 * a12; let c22 = a00 * a11 - a01 * a01;
  let o = 12u * j;
  pointData[o] = c00 / det; pointData[o + 1u] = c01 / det; pointData[o + 2u] = c02 / det;
  pointData[o + 3u] = c01 / det; pointData[o + 4u] = c11 / det; pointData[o + 5u] = c12 / det;
  pointData[o + 6u] = c02 / det; pointData[o + 7u] = c12 / det; pointData[o + 8u] = c22 / det;
  pointData[o + 9u] = gX.x; pointData[o + 10u] = gX.y; pointData[o + 11u] = gX.z;
}

var<workgroup> redM: array<array<f32, 12>, 64>;

// Per centre, one workgroup (csr = centres): column norms, LM diagonal, or C_i and g_c_i (MODE 2).
@compute @workgroup_size(64)
fn camKernel(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let i = wid.x;
  let base = P.nc + 1u;
  let sc = scal[SIGC() + i];
  var acc: array<f32, 12>;
  for (var e = 0u; e < 12u; e++) { acc[e] = 0.0; }
  for (var t = csr[i] + li; t < csr[i + 1u]; t += 64u) {
    let k = csr[base + t];
    let s = state[P.offScales + k];
    let os = obsState[k];
    if (MODE < 2u) {
      acc[0] += os.w * s * s;
    } else {
      let a0 = aux[2u * k];
      let a1 = aux[2u * k + 1u];
      let C = eye() * (a0.w * sc * sc) - outer(a0.xyz) * (a1.x * a1.z * a1.z);
      let j = obsIdx[k].y;
      let gXj = vec3<f32>(pointData[12u * j + 9u], pointData[12u * j + 10u], pointData[12u * j + 11u]);
      // E_k g_X with E_k = B_k A_j^-1 (WGSL matrices are column-major: M * v).
      let E = blockB(k) * ainv(j);
      let g = os.xyz * (os.w * s * sc) - a0.xyz * (a1.x * a1.z * a1.y) - E * gXj;
      for (var c = 0u; c < 3u; c++) { for (var r = 0u; r < 3u; r++) { acc[3u * r + c] += C[c][r]; } }
      acc[9] += g.x; acc[10] += g.y; acc[11] += g.z;
    }
  }
  redM[li] = acc;
  workgroupBarrier();
  var w = 32u;
  loop {
    if (w == 0u) { break; }
    if (li < w) { for (var e = 0u; e < 12u; e++) { redM[li][e] += redM[li + w][e]; } }
    workgroupBarrier();
    w = w / 2u;
  }
  if (li != 0u) { return; }
  let tot = redM[0];
  if (MODE == 0u) { scal[SIGC() + i] = 1.0 / (1.0 + sqrt(tot[0])); return; }
  if (MODE == 1u) { scal[DIAGC() + i] = clampDiag(sc * sc * tot[0]); return; }
  let dmp = scal[DIAGC() + i] * P.invRadius;
  for (var e = 0u; e < 12u; e++) { camOut[12u * i + e] = tot[e]; }
  camOut[12u * i] += dmp; camOut[12u * i + 4u] += dmp; camOut[12u * i + 8u] += dmp;
}

// Per centre pair, one workgroup (csr = pairs: centre pairs (2 each), starts, entries (2 each)):
// S[ia, ib] = [C_ia if ia == ib] - sum over shared tracks of B_a A_j^-1 B_b^T.
@compute @workgroup_size(64)
fn pairKernel(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let p = wid.x + wid.y * 65535u;
  if (p >= P.npairs) { return; }
  let ia = csr[2u * p];
  let ib = csr[2u * p + 1u];
  let starts = 2u * P.npairs;
  let entries = starts + P.npairs + 1u;
  var acc: array<f32, 12>;
  for (var e = 0u; e < 12u; e++) { acc[e] = 0.0; }
  for (var t = csr[starts + p] + li; t < csr[starts + p + 1u]; t += 64u) {
    let ka = csr[entries + 2u * t];
    let kb = csr[entries + 2u * t + 1u];
    let M = blockB(ka) * ainv(obsIdx[ka].y) * transpose(blockB(kb));
    for (var c = 0u; c < 3u; c++) { for (var r = 0u; r < 3u; r++) { acc[3u * r + c] += M[c][r]; } }
  }
  redM[li] = acc;
  workgroupBarrier();
  var w = 32u;
  loop {
    if (w == 0u) { break; }
    if (li < w) { for (var e = 0u; e < 9u; e++) { redM[li][e] += redM[li + w][e]; } }
    workgroupBarrier();
    w = w / 2u;
  }
  if (li != 0u) { return; }
  let n = 3u * P.nc;
  for (var r = 0u; r < 3u; r++) {
    for (var c = 0u; c < 3u; c++) {
      var v = -redM[0][3u * r + c];
      if (ia == ib) { v += camOut[12u * ia + 3u * r + c]; }
      sMat[(3u * ia + r) * n + 3u * ib + c] = v;
      if (ia != ib) { sMat[(3u * ib + c) * n + 3u * ia + r] = v; }
    }
  }
}

// Per point (csr = points): y_X = A^-1 (g_X - sum B_k^T y_c); step for the point: -sigma_X y_X.
@compute @workgroup_size(64)
fn backPoint(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= P.np) { return; }
  let base = P.np + 1u;
  var v = vec3<f32>(pointData[12u * j + 9u], pointData[12u * j + 10u], pointData[12u * j + 11u]);
  for (var t = csr[j]; t < csr[j + 1u]; t++) {
    let k = csr[base + t];
    let i = obsIdx[k].x;
    v = v - transpose(blockB(k)) * vec3<f32>(yc[3u * i], yc[3u * i + 1u], yc[3u * i + 2u]);
  }
  let y = ainv(j) * v;
  let sx = scal[SIGX() + j];
  let o = P.offPts + 4u * j;
  stepBuf[o] = -sx * y.x; stepBuf[o + 1u] = -sx * y.y; stepBuf[o + 2u] = -sx * y.z;
}

// Per observation: scale step, then the model decrease and the slope of the cost along the step.
@compute @workgroup_size(256)
fn backObs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let k = gid.x;
  var out = vec4<f32>();
  if (k < P.no) {
    let ij = obsIdx[k];
    let a0 = aux[2u * k];
    let a1 = aux[2u * k + 1u];
    let u = a0.xyz;
    let dc = stepV3(4u * ij.x);
    let dX = stepV3(P.offPts + 4u * ij.y);
    let ycv = vec3<f32>(yc[3u * ij.x], yc[3u * ij.x + 1u], yc[3u * ij.x + 2u]);
    let yX = -dX / scal[SIGX() + ij.y];
    var ds = 0.0;
    if (i32(k) != P.fixedScale) {
      let ys = a1.x * (a1.y - a1.z * dot(u, ycv) - a1.w * dot(u, yX));
      ds = -scal[SIGS() + k] * ys;
    }
    stepBuf[P.offScales + k] = ds;
    let os = obsState[k];
    let s = state[P.offScales + k];
    let sq = sqrt(os.w);
    let mr = sq * (s * (dc - dX) - u * ds);
    out.x = -dot(mr, sq * os.xyz + 0.5 * mr);
    out.y = os.w * (s * dot(os.xyz, dc - dX) - dot(u, os.xyz) * ds);
  }
  let t = reduce4(li, out, 256u);
  if (li == 0u) { partials[wid.x] = t; }
}

// Per state value: |x|^2 and |proj(x + alpha step) - x|^2; WRITE moves the state there.
@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let e = gid.x;
  var out = vec4<f32>();
  if (e < P.nState) {
    let x = state[e];
    var y = x + P.alpha * stepBuf[e];
    if (e >= P.offScales && i32(e - P.offScales) != P.fixedScale) { y = max(y, P.lb); }
    out = vec4<f32>(x * x, (y - x) * (y - x), 0.0, 0.0);
    if (WRITE == 1u) { state[e] = y; }
  }
  let t = reduce4(li, out, 256u);
  if (li == 0u) { partials[wid.x] = t; }
}
`;
/** Centre pairs that share a track, and the observation pairs that couple them. */
export function buildStructure(p) {
    const nc = p.centers.length / 3, np = p.points.length / 3, no = p.scales.length;
    const csrBy = (key, n) => {
        const out = new Uint32Array(n + 1 + no);
        for (let k = 0; k < no; k++)
            out[key[k] + 1]++;
        for (let a = 0; a < n; a++)
            out[a + 1] += out[a];
        const fill = out.slice(0, n);
        for (let k = 0; k < no; k++)
            out[n + 1 + fill[key[k]]++] = k;
        return out;
    };
    const csrPt = csrBy(p.obsPoint, np), csrCam = csrBy(p.obsCenter, nc);
    // Ordered observation pairs (a, b) of one track with centre(a) <= centre(b); all orders when equal.
    // Two passes over the tracks (count, then fill), with pair ids in order of first appearance.
    const pairId = new Int32Array(nc * nc).fill(-1), counts = new Uint32Array(nc * nc), pairCams = new Uint32Array(2 * nc * nc);
    const obsC = p.obsCenter, off = np + 1;
    let npairs = 0, total = 0;
    for (let j = 0; j < np; j++) {
        const s0 = csrPt[j], s1 = csrPt[j + 1];
        for (let ta = s0; ta < s1; ta++) {
            const ia = obsC[csrPt[off + ta]], row = ia * nc;
            for (let tb = s0; tb < s1; tb++) {
                const ib = obsC[csrPt[off + tb]];
                if (ia > ib)
                    continue;
                let pid = pairId[row + ib];
                if (pid < 0) {
                    pid = pairId[row + ib] = npairs;
                    pairCams[2 * npairs] = ia;
                    pairCams[2 * npairs + 1] = ib;
                    npairs++;
                }
                counts[pid]++;
                total++;
            }
        }
    }
    const pairs = new Uint32Array(3 * npairs + 1 + 2 * total);
    pairs.set(pairCams.subarray(0, 2 * npairs), 0);
    const starts = 2 * npairs, entries = starts + npairs + 1;
    for (let q = 0; q < npairs; q++)
        pairs[starts + q + 1] = pairs[starts + q] + counts[q];
    const fill = pairs.slice(starts, starts + npairs);
    for (let j = 0; j < np; j++) {
        const s0 = csrPt[j], s1 = csrPt[j + 1];
        for (let ta = s0; ta < s1; ta++) {
            const a = csrPt[off + ta], ia = obsC[a], row = ia * nc;
            for (let tb = s0; tb < s1; tb++) {
                const b = csrPt[off + tb], ib = obsC[b];
                if (ia > ib)
                    continue;
                const t = fill[pairId[row + ib]]++;
                pairs[entries + 2 * t] = a;
                pairs[entries + 2 * t + 1] = b;
            }
        }
    }
    return { csrPt, csrCam, pairs, npairs, entries: (pairs.length - entries) / 2 };
}
const preparedPipelines = new WeakMap();
/**
 * Compiles the solver's pipelines (in parallel) and the centre solver's, once per device; later calls
 * share the result. The worker calls it when it gets its device, so that compilation is done before
 * COLMAP reaches global positioning.
 */
export function preparePositioningGpu(device) {
    let ready = preparedPipelines.get(device);
    if (!ready) {
        ready = (async () => {
            const module = device.createShaderModule({ code: WGSL });
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter((m) => m.type === "error");
            if (errors.length)
                throw new Error(`WGSL: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
            const pipe = (entryPoint, constants = {}) => device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint, constants } });
            const [evalCost, evalWrite, obs, point, cam, pair, backPoint, backObs, norms, update] = await Promise.all([
                pipe("evalCost"), pipe("evalCost", { WRITE: 1 }),
                Promise.all([0, 1, 2].map((MODE) => pipe("obsKernel", { MODE }))),
                Promise.all([0, 1, 2].map((MODE) => pipe("pointKernel", { MODE }))),
                Promise.all([0, 1, 2].map((MODE) => pipe("camKernel", { MODE }))),
                pipe("pairKernel"), pipe("backPoint"), pipe("backObs"), pipe("update"), pipe("update", { WRITE: 1 }),
                prepareCentreSolver(device, CENTRE_RHS).catch(() => null),
            ]);
            return { evalCost, evalWrite, obs, point, cam, pair, backPoint, backObs, norms, update };
        })();
        ready.catch(() => preparedPipelines.delete(device));
        preparedPipelines.set(device, ready);
    }
    return ready;
}
// The centre system's right-hand side in camOut: 12 values per centre, g_c from the tenth.
const CENTRE_RHS = { stride: 12, offset: 9 };
/** The solver of solvePositioningCpu with its heavy stages on `device`; writes the solution into `p`. */
export async function solvePositioningGpu(p, device, o = {}) {
    const t0 = performance.now();
    const nc = p.centers.length / 3, np = p.points.length / 3, no = p.scales.length, n = 3 * nc;
    const fixed = p.fixedScale, lb = p.scaleLowerBound;
    const st = buildStructure(p);
    o.log?.(`GPU positioning: ${nc} centres, ${np} points, ${no} observations, ${st.npairs} centre pairs, ${st.entries} coupling terms; structure ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    const offPts = 4 * nc, offScales = 4 * nc + 4 * np, nState = offScales + no;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const made = [];
    const buf = (data) => {
        const size = typeof data === "number" ? data : data.byteLength;
        const b = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
        if (typeof data !== "number")
            device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
        made.push(b);
        return b;
    };
    const state0 = new Float32Array(nState);
    for (let i = 0; i < nc; i++)
        for (let e = 0; e < 3; e++)
            state0[4 * i + e] = p.centers[3 * i + e];
    for (let j = 0; j < np; j++)
        for (let e = 0; e < 3; e++)
            state0[offPts + 4 * j + e] = p.points[3 * j + e];
    state0.set(p.scales, offScales);
    const idx = new Uint32Array(2 * no), dir = new Float32Array(4 * no);
    for (let k = 0; k < no; k++) {
        idx[2 * k] = p.obsCenter[k];
        idx[2 * k + 1] = p.obsPoint[k];
        for (let e = 0; e < 3; e++)
            dir[4 * k + e] = p.obsDir[3 * k + e];
        dir[4 * k + 3] = p.obsWeight[k];
    }
    const wgObs = Math.ceil(no / 256), wgState = Math.ceil(nState / 256);
    const B = {
        // Two parameter slots (256 bytes apart), so that one submission can hold two settings.
        params: device.createBuffer({ size: 512, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        state: buf(state0), step: buf(4 * nState), obsIdx: buf(idx), obsDir: buf(dir), obsState: buf(16 * no),
        scal: buf(4 * (2 * nc + 2 * np + 2 * no)), aux: buf(32 * no), partials: buf(16 * Math.max(wgObs, wgState)),
        csrPt: buf(st.csrPt), csrCam: buf(st.csrCam), pairs: buf(st.pairs), pointData: buf(48 * np), camOut: buf(48 * nc),
        sMat: buf(4 * n * n), yc: buf(4 * n),
    };
    made.push(B.params);
    const P = await preparePositioningGpu(device);
    // Bind groups per pipeline, from the bindings its layout uses.
    const g1 = [B.state, B.step, B.obsIdx, B.obsDir, B.obsState, B.scal, B.aux, B.partials];
    const groups = new Map(), slot1 = new Map();
    const bind = (pl, csr, used) => {
        const g2 = [csr, B.pointData, B.camOut, B.sMat, B.yc];
        const p0 = (offset) => device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: B.params, offset, size: 64 } }] });
        const list = [p0(0)];
        slot1.set(pl, p0(256));
        list.push(device.createBindGroup({ layout: pl.getBindGroupLayout(1), entries: used.g1.map((b) => ({ binding: b, resource: { buffer: g1[b] } })) }));
        if (used.g2.length)
            list.push(device.createBindGroup({ layout: pl.getBindGroupLayout(2), entries: used.g2.map((b) => ({ binding: b, resource: { buffer: g2[b] } })) }));
        groups.set(pl, list);
    };
    // Bindings each entry point uses statically (override constants do not remove a use).
    bind(P.evalCost, null, { g1: [0, 1, 2, 3, 4, 7], g2: [] });
    bind(P.evalWrite, null, { g1: [0, 1, 2, 3, 4, 7], g2: [] });
    for (const pl of P.obs)
        bind(pl, null, { g1: [0, 2, 4, 5, 6], g2: [] });
    for (const pl of P.point)
        bind(pl, B.csrPt, { g1: [0, 4, 5, 6], g2: [0, 1] });
    for (const pl of P.cam)
        bind(pl, B.csrCam, { g1: [0, 2, 4, 5, 6], g2: [0, 1, 2] });
    bind(P.pair, B.pairs, { g1: [2, 5, 6], g2: [0, 1, 2, 3] });
    bind(P.backPoint, B.csrPt, { g1: [1, 2, 5, 6], g2: [0, 1, 4] });
    bind(P.backObs, null, { g1: [0, 1, 2, 4, 5, 6, 7], g2: [4] });
    bind(P.norms, null, { g1: [0, 1, 7], g2: [] });
    bind(P.update, null, { g1: [0, 1, 7], g2: [] });
    const params = new ArrayBuffer(64), pu = new Uint32Array(params), pi = new Int32Array(params), pf = new Float32Array(params);
    pu.set([nc, np, no, st.npairs]);
    pi[4] = fixed;
    pu.set([offPts, offScales, nState], 5);
    pf[8] = p.lossScale;
    pf[9] = p.lossScale * p.lossScale;
    pf[10] = lb;
    // invRadius: the LM damping; alpha: the step length of update; evalAlpha: of evalCost.
    const setParams = (invRadius, alpha, evalAlpha = alpha, slot = 0) => {
        pf[11] = invRadius;
        pf[12] = alpha;
        pf[13] = evalAlpha;
        device.queue.writeBuffer(B.params, 256 * slot, params);
    };
    // One compute pass per call: WebGPU orders the dispatches of a pass and makes each one's storage
    // writes visible to the next.
    const run = (steps, enc = device.createCommandEncoder()) => {
        const pass = enc.beginComputePass();
        for (const [pl, x, y, slot] of steps) {
            pass.setPipeline(pl);
            groups.get(pl).forEach((g, i) => pass.setBindGroup(i, i === 0 && slot === 1 ? slot1.get(pl) : g));
            pass.dispatchWorkgroups(x, y ?? 1);
        }
        pass.end();
        return enc;
    };
    const readback = async (enc, src, bytes) => {
        const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(rb.getMappedRange().slice(0));
        rb.unmap();
        rb.destroy();
        return out;
    };
    const sumPartials = (a, groups) => {
        const s = [0, 0, 0, 0];
        for (let g = 0; g < groups; g++)
            for (let e = 0; e < 4; e++)
                s[e] += a[4 * g + e];
        return s;
    };
    const pairDispatch = [Math.min(st.npairs, 65535), Math.ceil(st.npairs / 65535)];
    const wgPts = Math.ceil(np / 64);
    const sample = async (alpha, write) => {
        setParams(0, alpha);
        const r = await readback(run([[write ? P.evalWrite : P.evalCost, wgObs]]), B.partials, 16 * wgObs);
        const t = sumPartials(r, wgObs);
        return { x: alpha, f: 0.5 * t[0], g: t[1] };
    };
    const evaluate = async (alpha, write) => (await sample(alpha, write)).f;
    const norms = async (alpha, write) => {
        setParams(0, alpha);
        const r = await readback(run([[write ? P.update : P.norms, wgState]]), B.partials, 16 * wgState);
        const s = sumPartials(r, wgState);
        return { x: Math.sqrt(s[0]), d: Math.sqrt(s[1]) };
    };
    let cost = await evaluate(0, true);
    const initialCost = cost;
    setParams(0, 0);
    const scal = await readback(run([[P.obs[0], wgObs], [P.point[0], wgPts], [P.cam[0], nc]]), B.scal, 4 * nc);
    const sigC = Float64Array.from(scal.subarray(0, nc));
    let solver = null;
    if (o.centreSolve !== "cpu") {
        try {
            solver = await createCentreSolver(device, n, B.sMat, B.camOut, scal.slice(0, nc), CENTRE_RHS, { yc: B.yc, step: B.step }, o.centreRefine ?? 1);
        }
        catch (e) {
            o.log?.(`GPU centre solve unavailable (${e instanceof Error ? e.message : String(e)}); factorising on the CPU`);
        }
    }
    // The centre system on the CPU in f64 (the reference, and the fallback when a GPU pivot fails).
    // The penalty as both paths form it: mu = 1e-6 * mean(diag S) (from the GPU when it computed it),
    // a = f32(mu * invW2), entries a * f32(w_i w_j) on one axis.
    const tw = translationWeights(scal.subarray(0, nc));
    let lastS = null, lastG = null, lastA = 0;
    const cpuCentre = async (muGpu) => {
        const S = await readback(device.createCommandEncoder(), B.sMat, 4 * n * n);
        const camOut = await readback(device.createCommandEncoder(), B.camOut, 48 * nc);
        let tr = 0;
        for (let r = 0; r < n; r++)
            tr += S[r * n + r];
        const gc = new Float64Array(n);
        for (let i = 0; i < nc; i++)
            for (let e = 0; e < 3; e++)
                gc[3 * i + e] = camOut[12 * i + 9 + e];
        if (iterations === 1 && o.debug) {
            const full = new Float64Array(n * n);
            for (let r = 0; r < n; r++)
                for (let c = 0; c < n; c++)
                    full[r * n + c] = S[r * n + c];
            o.debug(full, gc);
        }
        const a = centrePenalty(muGpu ?? 1e-6 * tr / n, tw.invW2);
        centreMatrixF64(S, n, tw.w, a, Sd);
        lastS = S;
        lastG = gc;
        lastA = a;
        const ok = choleskyLower(Sd, n);
        if (ok)
            solveLower(Sd, n, gc, ycd);
        return ok;
    };
    let fallbacks = 0, checked = 0, tLine = 0;
    const worst = { gpu: 0, gpuFree: 0, f64: 0, f64Free: 0, diff: 0, steps: 0 };
    let radius = 1e4, decreaseFactor = 2, reuseDiagonal = false, oneSuccess = false;
    let iterations = 0, successful = 0, termination = "NO_CONVERGENCE (maximum iterations)";
    let tAssemble = 0, tChol = 0;
    const Sd = new Float64Array(n * n), ycd = new Float64Array(n), stepC = new Float32Array(4 * nc), ycf = new Float32Array(n);
    // A staging buffer for the readback of a whole iteration; copies are recorded between passes,
    // since several passes write their sums to the same partials buffer.
    const stageBytes = 16 * (3 * wgObs + wgState + 1 + nc);
    const stage = device.createBuffer({ size: stageBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    made.push(stage);
    let stageAt = 0;
    const toStage = (enc, src, bytes) => {
        const at = stageAt;
        enc.copyBufferToBuffer(src, 0, stage, at, bytes);
        stageAt += bytes;
        return at / 4;
    };
    const submitStage = async (enc) => {
        device.queue.submit([enc.finish()]);
        const bytes = stageAt;
        stageAt = 0;
        await stage.mapAsync(GPUMapMode.READ, 0, bytes);
        const out = new Float32Array(stage.getMappedRange(0, bytes).slice(0));
        stage.unmap();
        return out;
    };
    const sumAt = (r, at, groups) => sumPartials(r.subarray(at, at + 4 * groups), groups);
    // An accepted step is applied at the start of the next submission: the update, then the cost at the new state.
    let pendingStep = null;
    const applyPending = (enc) => {
        setParams(0, pendingStep, 0, 1);
        run([[P.update, wgState, 1, 1], [P.evalWrite, wgObs, 1, 1]], enc);
        return toStage(enc, B.partials, 16 * wgObs);
    };
    const flushPending = async () => {
        if (pendingStep === null)
            return;
        const enc = device.createCommandEncoder(), at = applyPending(enc);
        cost = 0.5 * sumAt(await submitStage(enc), at, wgObs)[0];
        pendingStep = null;
    };
    try {
        while (iterations < p.maxIterations) {
            iterations++;
            const ta = performance.now();
            if (!solver)
                await flushPending();
            const enc = device.createCommandEncoder();
            const atCost = pendingStep !== null ? applyPending(enc) : -1;
            // The assembly at the damping of this iteration; evalCost and the norms at the full step.
            setParams(1 / radius, 1, 1, 0);
            const steps = [];
            if (!reuseDiagonal)
                steps.push([P.obs[1], wgObs], [P.point[1], wgPts], [P.cam[1], nc]);
            reuseDiagonal = true;
            steps.push([P.obs[2], wgObs], [P.point[2], wgPts], [P.cam[2], nc], [P.pair, ...pairDispatch]);
            run(steps, enc);
            let model = 0, slope0 = 0, stepNow = stepC, gpuOk = false;
            let full = null, fullNorms = null;
            if (solver) {
                // One submission: the pending update, assembly, centre solve, back-substitution, the model,
                // the first line-search sample and the norms at the full step.
                solver.encode(enc, 1e-6);
                run([[P.backPoint, wgPts], [P.backObs, wgObs]], enc);
                const atModel = toStage(enc, B.partials, 16 * wgObs);
                run([[P.evalCost, wgObs]], enc);
                const atFull = toStage(enc, B.partials, 16 * wgObs);
                run([[P.norms, wgState]], enc);
                const atNorms = toStage(enc, B.partials, 16 * wgState);
                const atInfo = toStage(enc, solver.info, 16), atStep = toStage(enc, B.step, 16 * nc);
                const r = await submitStage(enc);
                if (atCost >= 0) {
                    cost = 0.5 * sumAt(r, atCost, wgObs)[0];
                    pendingStep = null;
                }
                gpuOk = !(r[atInfo] > 0);
                if (gpuOk) {
                    [model, slope0] = sumAt(r, atModel, wgObs);
                    const t = sumAt(r, atFull, wgObs), q = sumAt(r, atNorms, wgState);
                    full = { x: 1, f: 0.5 * t[0], g: t[1] };
                    fullNorms = { x: Math.sqrt(q[0]), d: Math.sqrt(q[1]) };
                    stepNow = r.slice(atStep, atStep + 4 * nc);
                }
                else
                    fallbacks++;
                tAssemble += performance.now() - ta;
                if (gpuOk && o.check && (await cpuCentre(r[atInfo + 1]))) {
                    // Both solutions of the same matrix against a reference refined in double-double.
                    const yf = await readback(device.createCommandEncoder(), solver.y, 8 * n);
                    const yg = new Float64Array(n);
                    let dn = 0, xn = 0;
                    for (let i = 0; i < n; i++) {
                        yg[i] = yf[2 * i] + yf[2 * i + 1];
                        dn = Math.max(dn, Math.abs(yg[i] - ycd[i]));
                        xn = Math.max(xn, Math.abs(ycd[i]));
                    }
                    const ref = refineReference(lastS, n, tw.w, lastA, lastG, Sd, ycd);
                    const eg = centreErrors(yg, ref, tw.w), ef = centreErrors(ycd, ref, tw.w);
                    worst.gpu = Math.max(worst.gpu, eg.all);
                    worst.gpuFree = Math.max(worst.gpuFree, eg.translationFree);
                    worst.f64 = Math.max(worst.f64, ef.all);
                    worst.f64Free = Math.max(worst.f64Free, ef.translationFree);
                    worst.diff = Math.max(worst.diff, dn / xn);
                    worst.steps = Math.max(worst.steps, ref.steps);
                    checked++;
                }
            }
            else {
                device.queue.submit([enc.finish()]);
            }
            if (!gpuOk) {
                const tc = performance.now();
                if (!solver)
                    tAssemble += tc - ta;
                const ok = await cpuCentre();
                tChol += performance.now() - tc;
                if (!ok) {
                    radius /= decreaseFactor;
                    decreaseFactor *= 2;
                    continue;
                }
                for (let i = 0; i < nc; i++)
                    for (let e = 0; e < 3; e++) {
                        stepC[4 * i + e] = -sigC[i] * ycd[3 * i + e];
                        ycf[3 * i + e] = ycd[3 * i + e];
                    }
                device.queue.writeBuffer(B.yc, 0, ycf);
                device.queue.writeBuffer(B.step, 0, stepC);
                setParams(1 / radius, 0);
                const mr = await readback(run([[P.backPoint, wgPts], [P.backObs, wgObs]]), B.partials, 16 * wgObs);
                [model, slope0] = sumPartials(mr, wgObs);
                stepNow = stepC;
            }
            if (!(model > 0)) {
                radius /= decreaseFactor;
                decreaseFactor *= 2;
                if (radius < 1e-32) {
                    termination = "CONVERGENCE (minimum trust region radius)";
                    break;
                }
                continue;
            }
            // Ceres' projected Armijo search; the minimum-step test uses the largest centre step.
            let dirMax = 0;
            for (let e = 0; e < 4 * nc; e++)
                dirMax = Math.max(dirMax, Math.abs(stepNow[e]));
            const tl = performance.now();
            const ls = await armijo(cost, slope0, dirMax, (a) => (a === 1 && full ? full : sample(a, false)));
            tLine += performance.now() - tl;
            const step = ls.step, f = ls.f;
            if (oneSuccess) {
                const nn = step === 1 && fullNorms ? fullNorms : await norms(step, false);
                if (nn.d <= 1e-8 * (nn.x + 1e-8)) {
                    termination = "CONVERGENCE (parameter tolerance)";
                    break;
                }
            }
            if (Math.abs(cost - f) <= p.functionTolerance * cost) {
                termination = "CONVERGENCE (function tolerance)";
                break;
            }
            const quality = (cost - f) / model;
            if (quality > 1e-3) {
                pendingStep = step;
                successful++;
                oneSuccess = true;
                radius = Math.min(1e16, radius / Math.max(1 / 3, 1 - (2 * quality - 1) ** 3));
                decreaseFactor = 2;
                reuseDiagonal = false;
            }
            else {
                radius /= decreaseFactor;
                decreaseFactor *= 2;
            }
            if (radius < 1e-32) {
                termination = "CONVERGENCE (minimum trust region radius)";
                break;
            }
        }
        await flushPending();
        const fin = await readback(device.createCommandEncoder(), B.state, 4 * nState);
        for (let i = 0; i < nc; i++)
            for (let e = 0; e < 3; e++)
                p.centers[3 * i + e] = fin[4 * i + e];
        for (let j = 0; j < np; j++)
            for (let e = 0; e < 3; e++)
                p.points[3 * j + e] = fin[offPts + 4 * j + e];
        for (let k = 0; k < no; k++)
            p.scales[k] = fin[offScales + k];
    }
    finally {
        made.forEach((b) => b.destroy());
        solver?.destroy();
    }
    if (solver)
        o.log?.(`GPU centre solve: ${iterations} systems of ${n}, ${fallbacks} CPU fallbacks` +
            (o.check ? `, ${checked} checked against a reference refined in double-double (at most ${worst.steps} steps): largest error ` +
                `GPU ${worst.gpu.toExponential(2)} (translation-free ${worst.gpuFree.toExponential(2)}), ` +
                `f64 ${worst.f64.toExponential(2)} (translation-free ${worst.f64Free.toExponential(2)}); GPU against f64 ${worst.diff.toExponential(2)}` : "") +
            `; line search ${(tLine / 1000).toFixed(1)} s`);
    return {
        initialCost, finalCost: cost, iterations, successful, termination,
        seconds: { total: (performance.now() - t0) / 1000, schur: tAssemble / 1000, cholesky: tChol / 1000 },
        gpuCentreSolve: !!solver, fallbacks, ...(o.check ? { check: worst } : {}),
    };
}
//# sourceMappingURL=positioning-gpu.js.map