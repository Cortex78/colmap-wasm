// Dense symmetric positive definite solve on WebGPU of a matrix already held in double-float
// (hi + lo, two f32; src/centre-solve-gpu.ts): blocked Cholesky factorisation into a copy,
// forward and back substitution, and steps of iterative refinement whose residuals b - S y are
// summed in quad-float from the double-float entries of S. Used for the reduced camera system of
// bundle adjustment (src/bundle-adjustment-gpu.ts).

import { DF, QF, checkFloatPairs } from "./centre-solve-gpu.ts";

const WGSL = /* wgsl */ `
${DF}
${QF}
struct Params { n: u32, k0: u32, bk: u32, nb: u32, rhs: u32, y: u32, rr: u32, d: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> S: array<vec2<f32>>;   // n x n, both triangles
@group(0) @binding(2) var<storage, read_write> L: array<vec2<f32>>;   // factor, lower triangle
@group(0) @binding(3) var<storage, read_write> V: array<vec2<f32>>;   // vectors: rhs, y, residual, correction at P offsets
@group(0) @binding(4) var<storage, read_write> info: array<u32>;      // [0]: 1 if a pivot was not positive
override B: u32 = 32u;

var<workgroup> blk: array<vec2<f32>, 1024>;
var<workgroup> rowA: array<vec2<f32>, 512>;
var<workgroup> rowB: array<vec2<f32>, 512>;
var<workgroup> acc: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn load(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.y; let c = g.x;
  if (r == 0u && c == 0u) { info[0] = 0u; }
  if (r >= P.n || c > r) { return; }
  L[r * P.n + c] = S[r * P.n + c];
}

@compute @workgroup_size(64)
fn potrf(@builtin(local_invocation_index) li: u32) {
  let n = P.n; let k0 = P.k0; let bk = P.bk;
  for (var e = li; e < bk * bk; e += 64u) {
    let i = e / bk; let j = e % bk;
    if (j <= i) { blk[i * B + j] = L[(k0 + i) * n + k0 + j]; }
  }
  workgroupBarrier();
  for (var j = 0u; j < bk; j++) {
    if (li == 0u) {
      let d = blk[j * B + j];
      if (!(d.x > 0.0)) { info[0] = 1u; }
      blk[j * B + j] = dfSqrt(d);
    }
    workgroupBarrier();
    let l = blk[j * B + j];
    for (var i = j + 1u + li; i < bk; i += 64u) { blk[i * B + j] = dfDiv(blk[i * B + j], l); }
    workgroupBarrier();
    let m = bk - j - 1u;
    for (var e = li; e < m * m; e += 64u) {
      let i = j + 1u + e / m; let c = j + 1u + e % m;
      if (c <= i) { blk[i * B + c] = dfAdd(blk[i * B + c], dfNeg(dfMul(blk[i * B + j], blk[c * B + j]))); }
    }
    workgroupBarrier();
  }
  for (var e = li; e < bk * bk; e += 64u) {
    let i = e / bk; let j = e % bk;
    if (j <= i) { L[(k0 + i) * n + k0 + j] = blk[i * B + j]; }
  }
}

@compute @workgroup_size(64)
fn trsm(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let n = P.n; let k0 = P.k0; let bk = P.bk;
  for (var e = li; e < bk * bk; e += 64u) {
    let i = e / bk; let j = e % bk;
    if (j <= i) { blk[i * B + j] = L[(k0 + i) * n + k0 + j]; }
  }
  workgroupBarrier();
  let r = k0 + bk + g.x;
  if (r >= n) { return; }
  var x: array<vec2<f32>, 32>;
  for (var j = 0u; j < bk; j++) {
    var v = L[r * n + k0 + j];
    for (var h = 0u; h < j; h++) { v = dfAdd(v, dfNeg(dfMul(x[h], blk[j * B + h]))); }
    x[j] = dfDiv(v, blk[j * B + j]);
  }
  for (var j = 0u; j < bk; j++) { L[r * n + k0 + j] = x[j]; }
}

@compute @workgroup_size(16, 16)
fn syrk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wg.x > wg.y) { return; }
  let n = P.n; let k0 = P.k0; let bk = P.bk; let t0 = k0 + bk;
  let i0 = t0 + 16u * wg.y; let j0 = t0 + 16u * wg.x;
  let li = lid.y * 16u + lid.x;
  for (var e = li; e < 16u * bk; e += 256u) {
    let rr = e / bk; let h = e % bk;
    rowA[rr * 32u + h] = select(vec2<f32>(), L[(i0 + rr) * n + k0 + h], i0 + rr < n);
    rowB[rr * 32u + h] = select(vec2<f32>(), L[(j0 + rr) * n + k0 + h], j0 + rr < n);
  }
  workgroupBarrier();
  let i = i0 + lid.y; let j = j0 + lid.x;
  if (i >= n || j > i) { return; }
  var a = vec2<f32>();
  for (var h = 0u; h < bk; h++) { a = dfAdd(a, dfMul(rowA[lid.y * 32u + h], rowB[lid.x * 32u + h])); }
  L[i * n + j] = dfAdd(L[i * n + j], dfNeg(a));
}

// L L^T x = V[src], into V[dst], one workgroup sweeping the columns.
fn substitute(li: u32, src: u32, dst: u32) {
  let n = P.n;
  for (var i = li; i < n; i += 256u) { V[dst + i] = V[src + i]; }
  storageBarrier();
  workgroupBarrier();
  for (var j = 0u; j < n; j++) {
    if (li == 0u) { V[dst + j] = dfDiv(V[dst + j], L[j * n + j]); }
    storageBarrier();
    workgroupBarrier();
    let yj = V[dst + j];
    for (var i = j + 1u + li; i < n; i += 256u) { V[dst + i] = dfAdd(V[dst + i], dfNeg(dfMul(L[i * n + j], yj))); }
    storageBarrier();
    workgroupBarrier();
  }
  for (var jj = 0u; jj < n; jj++) {
    let j = n - 1u - jj;
    if (li == 0u) { V[dst + j] = dfDiv(V[dst + j], L[j * n + j]); }
    storageBarrier();
    workgroupBarrier();
    let yj = V[dst + j];
    for (var i = li; i < j; i += 256u) { V[dst + i] = dfAdd(V[dst + i], dfNeg(dfMul(L[j * n + i], yj))); }
    storageBarrier();
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn solve(@builtin(local_invocation_index) li: u32) { substitute(li, P.rhs, P.y); }

// Residual rhs - S y in quad-float, one workgroup per row.
@compute @workgroup_size(256)
fn residual(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let n = P.n; let i = wg.x;
  var q = vec4<f32>();
  if (i < n) {
    for (var j = li; j < n; j += 256u) {
      let s = S[i * n + j]; let yj = V[P.y + j];
      q = qfAddProd(q, s.x, yj.x); q = qfAddProd(q, s.x, yj.y);
      q = qfAddProd(q, s.y, yj.x); q = qfAddProd(q, s.y, yj.y);
    }
  }
  acc[li] = q;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s /= 2u) {
    if (li < s) { let v = acc[li + s]; acc[li] = qfAddF(qfAddF(qfAddF(qfAddF(acc[li], v.x), v.y), v.z), v.w); }
    workgroupBarrier();
  }
  if (li == 0u && i < n) {
    let v = acc[0]; let b = V[P.rhs + i];
    let u = qfAddF(qfAddF(qfAddF(qfAddF(qfAddF(vec4<f32>(b.x, 0.0, 0.0, 0.0), b.y), -v.x), -v.y), -v.z), -v.w);
    V[P.rr + i] = quickTwoSum(u.x, u.y + u.z);
  }
}

@compute @workgroup_size(256)
fn correct(@builtin(local_invocation_index) li: u32) {
  substitute(li, P.rr, P.d);
  for (var i = li; i < P.n; i += 256u) { V[P.y + i] = dfAdd(V[P.y + i], V[P.d + i]); }
}
`;

const BLOCK = 32;
type Pipelines = Record<"load" | "potrf" | "trsm" | "syrk" | "solve" | "residual" | "correct", GPUComputePipeline> & { bgl: GPUBindGroupLayout };
const compiled = new WeakMap<GPUDevice, Promise<Pipelines>>();

/** Checks the device's float pairs and compiles the pipelines, once per device. */
export function prepareDenseSolver(device: GPUDevice): Promise<Pipelines> {
  let ready = compiled.get(device);
  if (!ready) {
    ready = (async () => {
      const check = await checkFloatPairs(device);
      if (!check.sum || (!check.prod[0] && !check.prod[1])) throw new Error(`float pairs are not exact on this device (${JSON.stringify(check)})`);
      const module = device.createShaderModule({ code: WGSL });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === "error");
      if (errors.length) throw new Error(`WGSL (dense solve): ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      const bgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
          ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as const } })),
        ],
      });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      const constants = { PROD: check.prod[0] ? 0 : 1, B: BLOCK };
      const names = ["load", "potrf", "trsm", "syrk", "solve", "residual", "correct"] as const;
      const list = await Promise.all(names.map((entryPoint) => device.createComputePipelineAsync({ layout, compute: { module, entryPoint, constants } })));
      return Object.assign(Object.fromEntries(names.map((nm, i) => [nm, list[i]])), { bgl }) as unknown as Pipelines;
    })();
    ready.catch(() => compiled.delete(device));
    compiled.set(device, ready);
  }
  return ready;
}

export interface DenseSolver {
  /** Encodes the factorisation of S, the solve of S y = V[rhs] into V[y] and `refine` refinement steps. */
  encode(enc: GPUCommandEncoder): void;
  /** info[0] = 1 if the factorisation met a non-positive pivot. */
  info: GPUBuffer;
  destroy(): void;
}

/**
 * A solver of S (n x n, double-float, in `S`) against vectors in `V` at the given offsets (in
 * double-float elements): rhs, y, and two scratch vectors of n.
 */
export async function createDenseSolver(
  device: GPUDevice, n: number, S: GPUBuffer, V: GPUBuffer, at: { rhs: number; y: number; rr: number; d: number }, refine = 1,
): Promise<DenseSolver> {
  const pl = await prepareDenseSolver(device);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const L = device.createBuffer({ size: Math.max(16, 8 * n * n), usage }), info = device.createBuffer({ size: 16, usage });
  const nb = Math.ceil(n / BLOCK), slot = 256;
  const params = device.createBuffer({ size: slot * (nb + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const all = new ArrayBuffer(slot * (nb + 1));
  for (let k = 0; k <= nb; k++) {
    const u = new Uint32Array(all, slot * k, 8), k0 = Math.min(k * BLOCK, n);
    u.set([n, k0, Math.min(BLOCK, n - k0), nb, at.rhs, at.y, at.rr, at.d]);
  }
  device.queue.writeBuffer(params, 0, all);
  const bg = device.createBindGroup({
    layout: pl.bgl,
    entries: [{ binding: 0, resource: { buffer: params, size: 32 } }, ...[S, L, V, info].map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
  });
  return {
    info,
    encode(enc) {
      const pass = enc.beginComputePass();
      const run = (p: GPUComputePipeline, k: number, x: number, y = 1) => { pass.setPipeline(p); pass.setBindGroup(0, bg, [slot * k]); pass.dispatchWorkgroups(x, y); };
      run(pl.load, 0, Math.ceil(n / 16), Math.ceil(n / 16));
      for (let k = 0; k < nb; k++) {
        const k0 = k * BLOCK, bk = Math.min(BLOCK, n - k0), rest = n - k0 - bk;
        run(pl.potrf, k, 1);
        if (rest > 0) {
          run(pl.trsm, k, Math.ceil(rest / 64));
          const t = Math.ceil(rest / 16);
          run(pl.syrk, k, t, t);
        }
      }
      run(pl.solve, 0, 1);
      for (let r = 0; r < refine; r++) {
        run(pl.residual, 0, n);
        run(pl.correct, 0, 1);
      }
      pass.end();
    },
    destroy() { [L, info, params].forEach((b) => b.destroy()); },
  };
}
