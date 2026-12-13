import { test } from "node:test";
import assert from "node:assert/strict";
import {
  bundleCost, bundleLayout, bundlePointsOnly, observe, quaternionPlus, solveBundleCpu, solvePointsCpu,
  type BundleProblem,
} from "../src/bundle-adjustment.ts";

function rng(seed: number) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()) };
}

/** Quaternion (x, y, z, w) of a world-to-camera rotation looking from C at the origin. */
function lookAt(C: number[]): number[] {
  const unit = (a: number[]) => a.map((v) => v / Math.hypot(...a));
  const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const z = unit(C.map((v) => -v)), x = unit(cross(z, [0, 0, 1])), y = cross(z, x);
  const R = [x, y, z]; // rows
  const tr = R[0][0] + R[1][1] + R[2][2];
  const w = Math.sqrt(1 + tr) / 2;
  return [(R[2][1] - R[1][2]) / (4 * w), (R[0][2] - R[2][0]) / (4 * w), (R[1][0] - R[0][1]) / (4 * w), w];
}

/** A ring of cameras around a cube of points, with one shared camera of the given model. */
function synthetic(model: number, params: number[], variable: number[], seed = 3, noise = 0.5) {
  const r = rng(seed), nf = 8, np = 300;
  const frames: number[] = [], X: number[] = [];
  for (let i = 0; i < nf; i++) {
    const a = (2 * Math.PI * i) / nf, C = [4 * Math.cos(a), 4 * Math.sin(a), 0.5 * Math.sin(2 * a)];
    const q = lookAt(C);
    // t = -R C
    const p: BundleProblem["frames"] = new Float64Array(7);
    p.set(q);
    const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    const qq = q;
    const tx = 2 * qq[0], ty = 2 * qq[1], tz = 2 * qq[2];
    M[0] = 1 - (ty * qq[1] + tz * qq[2]); M[1] = ty * qq[0] - tz * qq[3]; M[2] = tz * qq[0] + ty * qq[3];
    M[3] = ty * qq[0] + tz * qq[3]; M[4] = 1 - (tx * qq[0] + tz * qq[2]); M[5] = tz * qq[1] - tx * qq[3];
    M[6] = tz * qq[0] - ty * qq[3]; M[7] = tz * qq[1] + tx * qq[3]; M[8] = 1 - (tx * qq[0] + ty * qq[1]);
    frames.push(...q, ...[0, 1, 2].map((e) => -(M[3 * e] * C[0] + M[3 * e + 1] * C[1] + M[3 * e + 2] * C[2])));
  }
  for (let j = 0; j < np; j++) X.push(2 * r.u() - 1, 2 * r.u() - 1, 2 * r.u() - 1);
  const base: BundleProblem = {
    frames: Float64Array.from(frames), frameMode: new Int32Array(nf), frameFixed: new Int32Array(nf).fill(-1),
    cameraModel: Int32Array.of(model), cameraOffset: Int32Array.of(0, params.length), cameraParams: Float64Array.from(params),
    cameraVariable: Uint8Array.from(params.map((_, i) => (variable.includes(i) ? 1 : 0))),
    points: Float64Array.from(X), pointConstant: new Uint8Array(np),
    obsFrame: new Uint32Array(0), obsCamera: new Uint32Array(0), obsPoint: new Uint32Array(0), obsXy: new Float64Array(0),
    loss: 3, lossScale: 1, maxIterations: 100, functionTolerance: 1e-9, gradientTolerance: 1e-10, parameterTolerance: 1e-12,
    maxInvalidSteps: 10, initialRadius: 1e4, maxRadius: 1e16, minRadius: 1e-32, minRelativeDecrease: 1e-3,
    minDiagonal: 1e-6, maxDiagonal: 1e32, jacobiScaling: true,
  };
  // Observations of every point in every frame, with noise.
  const of: number[] = [], op: number[] = [], xy: number[] = [], rr = [0, 0];
  for (let f = 0; f < nf; f++)
    for (let j = 0; j < np; j++) {
      const tmp = { ...base, obsFrame: Uint32Array.of(f), obsCamera: Uint32Array.of(0), obsPoint: Uint32Array.of(j), obsXy: new Float64Array(2) };
      if (!observe(tmp, 0, base.frames, base.cameraParams, base.points, rr)) continue;
      of.push(f); op.push(j); xy.push(rr[0] + noise * r.n(), rr[1] + noise * r.n());
    }
  base.obsFrame = Uint32Array.from(of); base.obsCamera = new Uint32Array(of.length); base.obsPoint = Uint32Array.from(op); base.obsXy = Float64Array.from(xy);
  return { p: base, r };
}

test("projection Jacobians against finite differences", () => {
  for (const [model, params] of [[0, [500, 320, 240]], [1, [500, 520, 320, 240]], [2, [500, 320, 240, -0.08]], [3, [500, 320, 240, -0.08, 0.02]]] as [number, number[]][]) {
    const { p } = synthetic(model, params, []);
    const r0 = [0, 0], r1 = [0, 0], jac = { P: [0, 0, 0, 0, 0, 0], F: new Array(12).fill(0), C: [] as number[] };
    for (const k of [0, 17, 401, 1200]) {
      observe(p, k, p.frames, p.cameraParams, p.points, r0, jac);
      const h = 1e-6;
      let worst = 0;
      const cmp = (num: number[], ana: number[]) => {
        for (let e = 0; e < 2; e++) worst = Math.max(worst, Math.abs(num[e] - ana[e]) / (1 + Math.abs(ana[e])));
      };
      for (let e = 0; e < 3; e++) {
        const X = p.points.slice(); X[3 * p.obsPoint[k] + e] += h;
        observe(p, k, p.frames, p.cameraParams, X, r1);
        cmp([(r1[0] - r0[0]) / h, (r1[1] - r0[1]) / h], [jac.P[e], jac.P[3 + e]]);
      }
      for (let e = 0; e < 6; e++) {
        const F = p.frames.slice(), o = 7 * p.obsFrame[k];
        if (e < 3) { const d = [0, 0, 0]; d[e] = h; quaternionPlus(p.frames, o, d[0], d[1], d[2], F, o); }
        else F[o + 4 + e - 3] += h;
        observe(p, k, F, p.cameraParams, p.points, r1);
        cmp([(r1[0] - r0[0]) / h, (r1[1] - r0[1]) / h], [jac.F[e], jac.F[6 + e]]);
      }
      for (let e = 0; e < params.length; e++) {
        const C = p.cameraParams.slice(); C[e] += h * Math.max(1, Math.abs(C[e]));
        observe(p, k, p.frames, C, p.points, r1);
        const dh = h * Math.max(1, Math.abs(p.cameraParams[e]));
        cmp([(r1[0] - r0[0]) / dh, (r1[1] - r0[1]) / dh], [jac.C[e], jac.C[params.length + e]]);
      }
      assert.ok(worst < 1e-4, `model ${model}, observation ${k}: Jacobian error ${worst}`);
    }
  }
});

test("bundle adjustment converges from a perturbed start", () => {
  const { p, r } = synthetic(2, [500, 320, 240, -0.05], [0, 3]);
  // Gauge: frame 0 constant, frame 1's largest baseline coordinate held.
  p.frameMode[0] = 1; p.frameFixed[1] = 0;
  const truth = p.points.slice();
  for (let i = 0; i < p.points.length; i++) p.points[i] += 0.02 * r.n();
  for (let f = 2; f < 8; f++) for (let e = 4; e < 7; e++) p.frames[7 * f + e] += 0.02 * r.n();
  p.cameraParams[0] *= 1.03; p.cameraParams[3] = 0;
  const L = bundleLayout(p);
  const start = bundleCost(p, L).reduced;
  const s = solveBundleCpu(p);
  assert.ok(s.finalCost < 0.05 * start, `cost ${start} -> ${s.finalCost}`);
  // Noise 0.5 px on 2 residuals per observation: cost near 0.25 per observation.
  const perObs = s.finalCost / p.obsPoint.length;
  assert.ok(perObs > 0.15 && perObs < 0.35, `final cost per observation ${perObs}`);
  assert.ok(Math.abs(p.cameraParams[0] / 500 - 1) < 0.01 && Math.abs(p.cameraParams[3] + 0.05) < 0.01, `camera ${p.cameraParams}`);
  let err = 0;
  for (let i = 0; i < truth.length; i++) err = Math.max(err, Math.abs(p.points[i] - truth[i]));
  assert.ok(err < 0.05, `point error ${err}`);
  assert.equal(s.termination, 0, s.message);
});

test("points only: solvePointsCpu takes solveBundleCpu's steps bit for bit", () => {
  for (const [model, params, loss] of [[2, [500, 320, 240, -0.05], 0], [3, [500, 320, 240, -0.05, 0.01], 3], [1, [500, 520, 320, 240], 1]] as [number, number[], number][]) {
    const { p, r } = synthetic(model, params, []);
    // Retriangulation's refinements: every frame and camera held, a few points held too.
    p.frameMode.fill(1); p.loss = loss as BundleProblem["loss"]; p.maxIterations = 50;
    p.functionTolerance = 0; p.gradientTolerance = 1e-6; p.parameterTolerance = 0;
    for (let j = 0; j < p.pointConstant.length; j += 37) p.pointConstant[j] = 1;
    for (let i = 0; i < p.points.length; i++) p.points[i] += 0.05 * r.n();
    assert.ok(bundlePointsOnly(p));
    const q = { ...p, points: p.points.slice() };
    const a = solveBundleCpu(p), b = solvePointsCpu(q);
    assert.equal(b.iterations, a.iterations);
    assert.equal(b.successful, a.successful);
    assert.equal(b.initialCost, a.initialCost);
    assert.equal(b.finalCost, a.finalCost);
    assert.equal(b.message, a.message);
    assert.deepEqual(Array.from(q.points), Array.from(p.points));
  }
});
