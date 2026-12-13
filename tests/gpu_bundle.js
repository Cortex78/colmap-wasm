// Bundle adjustment on WebGPU against the double-precision reference, on synthetic problems.
// In a page served from the port mirror: const t = await import('/port/tests/gpu_bundle.js?v=1');
// await t.run() and read window.__gba.
const lib = await import('/port/demo/vendor/colmap-wasm/dist/index.js');

function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()) };
}
const unit = a => a.map(v => v / Math.hypot(...a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function lookAt(C) {
  const z = unit(C.map(v => -v)), x = unit(cross(z, [0, 0, 1])), y = cross(z, x), R = [x, y, z];
  const [w, qx, qy, qz] = lib.quaternion(R.flat());
  return { q: [qx, qy, qz, w], R };
}

/**
 * A ring of frames around a cube of points; cameras: 'shared' (one SIMPLE_RADIAL, f and k free) or 'per-image'
 * (one each, f and k free). Each point seen by `visible` frames. Gauge: frame 0 constant, frame 1's x held.
 */
export function synthetic({ frames: nf = 40, points: np = 4000, visible = 6, cameras = 'shared', mode = 0, seed = 5, noise = 0.5, loss = 3, duplicates = 0 } = {}) {
  const r = rng(seed), f0 = 800, W = 1600, H = 1200;
  const frames = new Float64Array(7 * nf), X = new Float64Array(3 * np);
  const poses = [];
  for (let i = 0; i < nf; i++) {
    const a = (2 * Math.PI * i) / nf, C = [5 * Math.cos(a), 5 * Math.sin(a), 0.6 * Math.sin(3 * a)];
    const { q, R } = lookAt(C);
    const t = R.map(row => -(row[0] * C[0] + row[1] * C[1] + row[2] * C[2]));
    frames.set([...q, ...t], 7 * i); poses.push({ R, t });
  }
  for (let j = 0; j < 3 * np; j++) X[j] = 2 * r.u() - 1;
  const nc = cameras === 'shared' ? 1 : nf;
  const cameraParams = new Float64Array(4 * nc), cameraVariable = new Uint8Array(4 * nc), cameraOffset = new Int32Array(nc + 1);
  for (let c = 0; c < nc; c++) { cameraParams.set([f0 * (1 + 0.01 * r.n()), W / 2, H / 2, -0.03], 4 * c); cameraVariable.set([1, 0, 0, 1], 4 * c); cameraOffset[c + 1] = 4 * (c + 1); }
  const of = [], oc = [], op = [], xy = [];
  for (let j = 0; j < np; j++) {
    const start = Math.floor(r.u() * nf);
    for (let s = 0; s < visible; s++) {
      const i = (start + s) % nf, { R, t } = poses[i], c = cameras === 'shared' ? 0 : i;
      const P = R.map((row, e) => row[0] * X[3 * j] + row[1] * X[3 * j + 1] + row[2] * X[3 * j + 2] + t[e]);
      if (P[2] < 0.5) continue;
      const u = P[0] / P[2], v = P[1] / P[2], k = cameraParams[4 * c + 3], g = 1 + k * (u * u + v * v), f = cameraParams[4 * c];
      of.push(i); oc.push(c); op.push(j); xy.push(f * u * g + W / 2 + noise * r.n(), f * v * g + H / 2 + noise * r.n());
      if (r.u() < 0.01) xy[xy.length - 1] += 40; // a few outliers for the robust loss
      // GLOMAP's tracks can hold a point twice in one frame (two keypoints near each other): a second observation.
      if (duplicates && r.u() < duplicates) { of.push(i); oc.push(c); op.push(j); xy.push(xy[xy.length - 2] + 0.8 * r.n(), xy[xy.length - 1] + 0.8 * r.n()); }
    }
  }
  const p = {
    frames, frameMode: new Int32Array(nf).fill(mode), frameFixed: new Int32Array(nf).fill(-1),
    cameraModel: new Int32Array(nc).fill(2), cameraOffset, cameraParams, cameraVariable,
    points: X, pointConstant: new Uint8Array(np),
    obsFrame: Uint32Array.from(of), obsCamera: Uint32Array.from(oc), obsPoint: Uint32Array.from(op), obsXy: Float64Array.from(xy),
    loss, lossScale: 1, maxIterations: 100, functionTolerance: 1e-6, gradientTolerance: 1e-10, parameterTolerance: 1e-8,
    maxInvalidSteps: 10, initialRadius: 1e4, maxRadius: 1e16, minRadius: 1e-32, minRelativeDecrease: 1e-3, minDiagonal: 1e-6, maxDiagonal: 1e32, jacobiScaling: true,
  };
  p.frameMode[0] = 1; p.frameFixed[1] = 0;
  // Perturb the start.
  for (let j = 0; j < 3 * np; j++) p.points[j] += 0.01 * r.n();
  for (let i = 2; i < nf; i++) for (let e = 4; e < 7; e++) p.frames[7 * i + e] += 0.01 * r.n();
  for (let c = 0; c < nc; c++) { p.cameraParams[4 * c] *= 1.01; p.cameraParams[4 * c + 3] = 0; }
  return p;
}

const clone = p => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, ArrayBuffer.isView(v) ? v.slice() : v]));

export async function compare(opts = {}, device) {
  const p = synthetic(opts), q = clone(p);
  const logs = [];
  const tg = performance.now();
  const g = await lib.solveBundleGpu(p, device, { log: l => logs.push(l) });
  const gpuMs = performance.now() - tg;
  const tc = performance.now();
  const c = lib.solveBundleCpu(q, l => logs.push('cpu ' + l));
  const cpuMs = performance.now() - tc;
  let df = 0, dc = 0, dx = 0;
  for (let i = 0; i < p.frames.length; i++) df = Math.max(df, Math.abs(p.frames[i] - q.frames[i]));
  for (let i = 0; i < p.cameraParams.length; i++) dc = Math.max(dc, Math.abs(p.cameraParams[i] - q.cameraParams[i]) / Math.max(1, Math.abs(q.cameraParams[i])));
  for (let i = 0; i < p.points.length; i++) dx = Math.max(dx, Math.abs(p.points[i] - q.points[i]));
  return {
    opts, obs: p.obsPoint.length,
    gpu: { initial: g.initialCost, final: g.finalCost, iterations: g.iterations, successful: g.successful, message: g.message, ms: +gpuMs.toFixed(0), seconds: g.seconds },
    cpu: { initial: c.initialCost, final: c.finalCost, iterations: c.iterations, successful: c.successful, message: c.message, ms: +cpuMs.toFixed(0) },
    diff: { initial: g.initialCost / c.initialCost - 1, final: g.finalCost / c.finalCost - 1, frames: df, cameras: dc, points: dx },
    logs,
  };
}

export async function run(cases = [
  { frames: 12, points: 600, visible: 5 },
  { frames: 12, points: 600, visible: 5, cameras: 'per-image' },
  { frames: 12, points: 600, visible: 5, mode: 2 },
  { frames: 12, points: 600, visible: 5, loss: 0 },
  { frames: 40, points: 4000, visible: 6 },
  { frames: 12, points: 600, visible: 5, duplicates: 0.05 },
  { frames: 12, points: 600, visible: 5, cameras: 'per-image', duplicates: 0.05 },
]) {
  const out = window.__gba = { done: false, results: [] };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
    for (const c of cases) {
      try { out.results.push(await compare(c, device)); } catch (e) { out.results.push({ opts: c, error: String(e.stack || e) }); }
    }
    device.destroy();
  } catch (e) { out.error = String(e.stack || e); }
  out.done = true;
  return out;
}
