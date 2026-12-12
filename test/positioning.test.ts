// The double-precision positioning solver on a synthetic problem with known cameras and points.
import assert from "node:assert/strict";
import { test } from "node:test";
import { positioningCost, solvePositioningCpu, type PositioningProblem } from "../src/positioning.ts";

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function problem(nc: number, np: number, noise: number, seed: number): { p: PositioningProblem; C: number[][] } {
  const u = rng(seed);
  const C = Array.from({ length: nc }, (_, i) => [4 * Math.cos((2 * Math.PI * i) / nc), 4 * Math.sin((2 * Math.PI * i) / nc), u() - 0.5]);
  const P = Array.from({ length: np }, () => [2 * u() - 1, 2 * u() - 1, 2 * u() - 1]);
  const oc: number[] = [], op: number[] = [], dir: number[] = [];
  P.forEach((X, j) => {
    const first = Math.floor(u() * nc), len = 3 + Math.floor(u() * 6);
    for (let t = 0; t < len; t++) {
      const i = (first + t) % nc;
      const d = X.map((v, e) => v - C[i][e] + noise * (u() - 0.5));
      const n = Math.hypot(...d);
      oc.push(i); op.push(j); dir.push(...d.map((v) => v / n));
    }
  });
  const no = oc.length;
  return {
    C,
    p: {
      centers: Float64Array.from({ length: 3 * nc }, () => 100 * (2 * u() - 1)),
      points: Float64Array.from({ length: 3 * np }, () => 100 * (2 * u() - 1)),
      scales: new Float64Array(no).fill(1),
      obsCenter: Uint32Array.from(oc), obsPoint: Uint32Array.from(op), obsDir: Float64Array.from(dir),
      obsWeight: new Float64Array(no).fill(0.5),
      fixedScale: 0, lossScale: 0.1, scaleLowerBound: 1e-5, maxIterations: 100, functionTolerance: 1e-5,
    },
  };
}

test("recovers camera centres up to scale and translation", async () => {
  const { p, C } = problem(24, 1500, 0, 3);
  const start = positioningCost(p);
  const r = await solvePositioningCpu(p);
  assert.ok(r.finalCost < start * 1e-6, `cost ${start} -> ${r.finalCost} (${r.termination})`);
  assert.equal(r.finalCost, positioningCost(p));
  // Compare centre offsets from the first centre, after the best scale.
  const off = (c: ArrayLike<number>, i: number) => [0, 1, 2].map((e) => c[3 * i + e] - c[e]);
  const est = C.map((_, i) => off(p.centers, i)), tru = C.map((c) => c.map((v, e) => v - C[0][e]));
  let num = 0, den = 0;
  est.forEach((v, i) => v.forEach((x, e) => { num += x * tru[i][e]; den += x * x; }));
  const lambda = num / den;
  const err = Math.max(...est.map((v, i) => Math.hypot(...v.map((x, e) => lambda * x - tru[i][e]))));
  assert.ok(err < 1e-4, `max centre error ${err} (ring radius 4)`);
});
