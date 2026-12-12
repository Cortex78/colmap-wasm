// Dense symmetric positive definite solve on WebGPU for the centre system of global positioning
// (src/positioning-gpu.ts): blocked Cholesky factorisation and triangular solves in emulated
// double precision ("double-float": a value is hi + lo, two f32), so the result matches a
// double-precision factorisation without the matrix leaving the GPU.
//
// The error-free transformations under it (two-sum, two-product) hold only if the shader
// compiler neither reassociates nor contracts float operations; checkFloatPairs() measures that
// on the device, and createCentreSolver() refuses a device where neither product form is exact.

const DF = /* wgsl */ `
// Product form: 0 = fma (exact if fused), 1 = Dekker splitting (exact if not contracted).
override PROD: u32 = 0u;

fn twoSum(a: f32, b: f32) -> vec2<f32> { let s = a + b; let v = s - a; return vec2<f32>(s, (a - (s - v)) + (b - v)); }
fn quickTwoSum(a: f32, b: f32) -> vec2<f32> { let s = a + b; return vec2<f32>(s, b - (s - a)); }
fn split(a: f32) -> vec2<f32> { let t = 4097.0 * a; let hi = t - (t - a); return vec2<f32>(hi, a - hi); }
fn twoProd(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  if (PROD == 0u) { return vec2<f32>(p, fma(a, b, -p)); }
  let x = split(a); let y = split(b);
  return vec2<f32>(p, ((x.x * y.x - p) + x.x * y.y + x.y * y.x) + x.y * y.y);
}
fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = twoSum(a.x, b.x); let t = twoSum(a.y, b.y);
  let u = quickTwoSum(s.x, s.y + t.x);
  return quickTwoSum(u.x, u.y + t.y);
}
fn dfNeg(a: vec2<f32>) -> vec2<f32> { return -a; }
fn dfMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let p = twoProd(a.x, b.x); return quickTwoSum(p.x, p.y + (a.x * b.y + a.y * b.x)); }
fn dfDiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let q1 = a.x / b.x;
  let r = dfAdd(a, dfNeg(dfMul(vec2<f32>(q1, 0.0), b)));
  let q2 = r.x / b.x;
  let r2 = dfAdd(r, dfNeg(dfMul(vec2<f32>(q2, 0.0), b)));
  let q3 = r2.x / b.x;
  return dfAdd(quickTwoSum(q1, q2), vec2<f32>(q3, 0.0));
}
fn dfSqrt(a: vec2<f32>) -> vec2<f32> {
  if (a.x <= 0.0) { return vec2<f32>(0.0, 0.0); }
  let x = sqrt(a.x);
  let r = dfAdd(a, dfNeg(twoProd(x, x)));
  return quickTwoSum(x, r.x / (2.0 * x));
}
`;

const WGSL = /* wgsl */ `
${DF}
struct Params { n: u32, k0: u32, bk: u32, nb: u32, penalty: f32, wNorm2: f32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;        // n x n, from the assembly (both triangles)
@group(0) @binding(2) var<storage, read_write> L: array<vec2<f32>>;  // n x n, lower triangle used
@group(0) @binding(3) var<storage, read_write> rhs: array<f32>;      // right-hand side, stride RHS_STRIDE
@group(0) @binding(4) var<storage, read_write> y: array<vec2<f32>>;  // solution
@group(0) @binding(5) var<storage, read_write> sig: array<f32>;      // per centre: Jacobi scale sigma
@group(0) @binding(6) var<storage, read_write> info: array<f32>;     // [0]: failed pivot flag, [1]: penalty
@group(0) @binding(7) var<storage, read_write> yc: array<f32>;       // solution in f32 (scaled variables)
@group(0) @binding(8) var<storage, read_write> step: array<f32>;     // centre step -sigma y, 4 per centre

override RHS_STRIDE: u32 = 1u;   // rhs[i] at rhs[(i / 3) * RHS_STRIDE + RHS_OFFSET + i % 3]
override RHS_OFFSET: u32 = 0u;
override B: u32 = 32u;

var<workgroup> red: array<f32, 256>;
var<workgroup> blk: array<vec2<f32>, 1024>;   // B x B (B <= 32)
var<workgroup> rowA: array<vec2<f32>, 512>;   // 16 x 32
var<workgroup> rowB: array<vec2<f32>, 512>;

// One workgroup: the trace of S and the translation penalty (penalty * mean diagonal).
@compute @workgroup_size(256)
fn prepare(@builtin(local_invocation_index) li: u32) {
  var t = 0.0;
  for (var i = li; i < P.n; i += 256u) { t += S[i * P.n + i]; }
  red[li] = t;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s /= 2u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) { info[0] = 0.0; info[1] = P.penalty * red[0] / f32(P.n); }
}

// L = symmetric part of S (exact) plus the translation penalty mu / |w|^2 * w_r w_c for entries on the
// same axis, w = 1 / sigma: the centre translation in scaled variables.
@compute @workgroup_size(16, 16)
fn load(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.y; let c = g.x;
  if (r >= P.n || c > r) { return; }
  let s = twoSum(S[r * P.n + c], S[c * P.n + r]);
  var v = vec2<f32>(0.5 * s.x, 0.5 * s.y);
  if (r % 3u == c % 3u && P.wNorm2 > 0.0) {
    v = dfAdd(v, twoProd(info[1] / P.wNorm2, 1.0 / (sig[r / 3u] * sig[c / 3u])));
  }
  L[r * P.n + c] = v;
}

// The solution in f32 and the centre step -sigma y.
@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= P.n) { return; }
  let v = y[i];
  yc[i] = v.x + v.y;
  let d = dfMul(v, vec2<f32>(-sig[i / 3u], 0.0));
  step[4u * (i / 3u) + i % 3u] = d.x + d.y;
  if (i % 3u == 2u) { step[4u * (i / 3u) + 3u] = 0.0; }
}

// Cholesky of the diagonal block at k0 (size bk), one workgroup, in workgroup memory.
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
      if (!(d.x > 0.0)) { info[0] = 1.0; }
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

// Rows below the diagonal block: L[r, block] = L[r, block] * L_kk^-T, one thread per row.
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

// Trailing update: L[i, j] -= L[i, block] . L[j, block] for i >= j beyond the block; 16 x 16 tiles.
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
  var acc = vec2<f32>();
  for (var h = 0u; h < bk; h++) { acc = dfAdd(acc, dfMul(rowA[lid.y * 32u + h], rowB[lid.x * 32u + h])); }
  L[i * n + j] = dfAdd(L[i * n + j], dfNeg(acc));
}

// Forward and back substitution, one workgroup sweeping the columns: L L^T y = rhs.
@compute @workgroup_size(256)
fn solve(@builtin(local_invocation_index) li: u32) {
  let n = P.n;
  for (var i = li; i < n; i += 256u) { y[i] = vec2<f32>(rhs[(i / 3u) * RHS_STRIDE + RHS_OFFSET + i % 3u], 0.0); }
  storageBarrier();
  workgroupBarrier();
  for (var j = 0u; j < n; j++) {
    if (li == 0u) { y[j] = dfDiv(y[j], L[j * n + j]); }
    storageBarrier();
    workgroupBarrier();
    let yj = y[j];
    for (var i = j + 1u + li; i < n; i += 256u) { y[i] = dfAdd(y[i], dfNeg(dfMul(L[i * n + j], yj))); }
    storageBarrier();
    workgroupBarrier();
  }
  for (var jj = 0u; jj < n; jj++) {
    let j = n - 1u - jj;
    if (li == 0u) { y[j] = dfDiv(y[j], L[j * n + j]); }
    storageBarrier();
    workgroupBarrier();
    let yj = y[j];
    for (var i = li; i < j; i += 256u) { y[i] = dfAdd(y[i], dfNeg(dfMul(L[j * n + i], yj))); }
    storageBarrier();
    workgroupBarrier();
  }
}
`;

const CHECK = /* wgsl */ `
${DF}
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= arrayLength(&a)) { return; }
  out[i] = vec4<f32>(twoSum(a[i], b[i]), twoProd(a[i], b[i]));
}
`;

/**
 * Whether two-sum and two-product are exact on this device, for each product form
 * (0: fma, 1: Dekker splitting). Exact means hi + lo equals the double-precision sum or product.
 */
export async function checkFloatPairs(device: GPUDevice): Promise<{ sum: boolean; prod: [boolean, boolean] }> {
  const n = 4096, a = new Float32Array(n), b = new Float32Array(n);
  let seed = 12345;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296 - 0.5) * 2 ** Math.floor(((seed >>> 8) % 40) - 20);
  for (let i = 0; i < n; i++) { a[i] = rnd(); b[i] = rnd(); }
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const ba = device.createBuffer({ size: 4 * n, usage }), bb = device.createBuffer({ size: 4 * n, usage });
  device.queue.writeBuffer(ba, 0, a); device.queue.writeBuffer(bb, 0, b);
  const module = device.createShaderModule({ code: CHECK });
  const res = { sum: true, prod: [true, true] as [boolean, boolean] };
  for (const PROD of [0, 1]) {
    const out = device.createBuffer({ size: 16 * n, usage }), rb = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const pl = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main", constants: { PROD } } });
    const bg = device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [ba, bb, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(pl); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(n / 64); pass.end();
    enc.copyBufferToBuffer(out, 0, rb, 0, 16 * n);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const o = new Float32Array(rb.getMappedRange());
    for (let i = 0; i < n; i++) {
      if (o[4 * i] + o[4 * i + 1] !== a[i] + b[i]) res.sum = false;
      if (o[4 * i + 2] + o[4 * i + 3] !== a[i] * b[i]) res.prod[PROD] = false;
    }
    rb.unmap(); rb.destroy(); out.destroy();
  }
  ba.destroy(); bb.destroy();
  return res;
}

export interface CentreSolver {
  /** Factorises the symmetric part of S plus the translation penalty and solves for the right-hand side. */
  encode(enc: GPUCommandEncoder, penalty: number, stages?: { factor?: boolean; solve?: boolean }): void;
  /** Solution, double-float pairs (hi, lo) per unknown. */
  y: GPUBuffer;
  /** [0] > 0 if a pivot was not positive (the factorisation failed), [1] the penalty applied. */
  info: GPUBuffer;
  destroy(): void;
}

/**
 * A solver for the n x n system in `S` (f32, row-major, both triangles) with right-hand side in
 * `rhs` (entry i at rhs[(i / 3) * stride + offset + i % 3]); `sigma` holds the Jacobi scale of each
 * centre (n / 3 values). The solution goes to `y` (double-float) and, in f32, to `out.yc`, with the
 * centre step -sigma y in `out.step` (4 per centre). Throws if the device's float pairs are not
 * exact in either product form.
 */
const BLOCK = 32;
type Pipelines = { bgl: GPUBindGroupLayout; pl: Record<"prepare" | "load" | "potrf" | "trsm" | "syrk" | "solve" | "finish", GPUComputePipeline> };
const compiled = new WeakMap<GPUDevice, Map<string, Promise<Pipelines>>>();

/**
 * Checks the device's float pairs and compiles the solver's pipelines (in parallel), once per device
 * and right-hand-side layout; later calls share the result. Call it ahead of time to take the
 * compilation off the solve.
 */
export function prepareCentreSolver(device: GPUDevice, layout: { stride: number; offset: number }): Promise<Pipelines> {
  let byKey = compiled.get(device);
  if (!byKey) compiled.set(device, (byKey = new Map()));
  const key = `${layout.stride}:${layout.offset}`;
  let ready = byKey.get(key);
  if (!ready) {
    ready = (async () => {
      const check = await checkFloatPairs(device);
      if (!check.sum || (!check.prod[0] && !check.prod[1])) throw new Error(`float pairs are not exact on this device (${JSON.stringify(check)})`);
      const PROD = check.prod[0] ? 0 : 1;
      const module = device.createShaderModule({ code: WGSL });
      const info0 = await module.getCompilationInfo();
      const errors = info0.messages.filter((m) => m.type === "error");
      if (errors.length) throw new Error(`WGSL: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      const bgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
          ...[1, 2, 3, 4, 5, 6, 7, 8].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as const } })),
        ],
      });
      const layoutP = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      const constants = { PROD, RHS_STRIDE: layout.stride, RHS_OFFSET: layout.offset, B: BLOCK };
      const names = ["prepare", "load", "potrf", "trsm", "syrk", "solve", "finish"] as const;
      const list = await Promise.all(names.map((entryPoint) => device.createComputePipelineAsync({ layout: layoutP, compute: { module, entryPoint, constants } })));
      return { bgl, pl: Object.fromEntries(names.map((nm, i) => [nm, list[i]])) as Pipelines["pl"] };
    })();
    ready.catch(() => byKey!.delete(key));
    byKey.set(key, ready);
  }
  return ready;
}

export async function createCentreSolver(
  device: GPUDevice, n: number, S: GPUBuffer, rhs: GPUBuffer, sigma: Float32Array,
  layout: { stride: number; offset: number }, out?: { yc: GPUBuffer; step: GPUBuffer },
): Promise<CentreSolver> {
  const { bgl, pl } = await prepareCentreSolver(device, layout);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const L = device.createBuffer({ size: 8 * n * n, usage }), y = device.createBuffer({ size: 8 * n, usage });
  const nc = n / 3, own: GPUBuffer[] = [];
  const wb = device.createBuffer({ size: 4 * Math.max(4, nc), usage }), info = device.createBuffer({ size: 16, usage });
  device.queue.writeBuffer(wb, 0, sigma.buffer as ArrayBuffer, sigma.byteOffset, 4 * nc);
  let wNorm2 = 0;
  for (let i = 0; i < nc; i++) wNorm2 += 1 / (sigma[i] * sigma[i]);
  const outs = out ?? { yc: device.createBuffer({ size: 4 * n, usage }), step: device.createBuffer({ size: 16 * nc, usage }) };
  if (!out) own.push(outs.yc, outs.step);
  const bsz = BLOCK, nb = Math.ceil(n / bsz);
  // One uniform slot per panel (dynamic offsets), so a whole factorisation encodes into one submit.
  const slot = 256, params = device.createBuffer({ size: slot * (nb + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg = device.createBindGroup({
    layout: bgl,
    entries: [{ binding: 0, resource: { buffer: params, size: 32 } }, ...[S, L, rhs, y, wb, info, outs.yc, outs.step].map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
  });
  const writeParams = (penalty: number) => {
    const all = new ArrayBuffer(slot * (nb + 1));
    for (let k = 0; k <= nb; k++) {
      const u = new Uint32Array(all, slot * k, 8), f = new Float32Array(all, slot * k, 8);
      const k0 = Math.min(k * bsz, n);
      u[0] = n; u[1] = k0; u[2] = Math.min(bsz, n - k0); u[3] = nb; f[4] = penalty; f[5] = wNorm2;
    }
    device.queue.writeBuffer(params, 0, all);
  };
  return {
    y, info,
    encode(enc, penalty, stages = {}) {
      const doFactor = stages.factor !== false, doSolve = stages.solve !== false;
      writeParams(penalty);
      const pass = enc.beginComputePass();
      const run = (p: GPUComputePipeline, k: number, x: number, yy = 1) => { pass.setPipeline(p); pass.setBindGroup(0, bg, [slot * k]); pass.dispatchWorkgroups(x, yy); };
      if (doFactor) run(pl.prepare, 0, 1);
      if (doFactor) run(pl.load, 0, Math.ceil(n / 16), Math.ceil(n / 16));
      for (let k = 0; doFactor && k < nb; k++) {
        const k0 = k * bsz, bk = Math.min(bsz, n - k0), rest = n - k0 - bk;
        run(pl.potrf, k, 1);
        if (rest > 0) {
          run(pl.trsm, k, Math.ceil(rest / 64));
          const t = Math.ceil(rest / 16);
          run(pl.syrk, k, t, t);
        }
      }
      if (doSolve) { run(pl.solve, 0, 1); run(pl.finish, 0, Math.ceil(n / 64)); }
      pass.end();
    },
    destroy() { [L, y, wb, info, params, ...own].forEach((b) => b.destroy()); },
  };
}
