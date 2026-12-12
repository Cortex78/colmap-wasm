import { test } from "node:test";
import assert from "node:assert/strict";
import { centreErrors, centreMatrixF64, choleskyLower, refineReference, solveLower } from "../src/centre-reference.ts";
import { centrePenalty, translationWeights } from "../src/centre-solve-gpu.ts";

// Random SPD centre systems: the double-double refinement converges, and the f64 solution's error
// against it grows with the condition number as cond * 2^-53 does.
test("double-double reference of the centre system", () => {
  let seed = 11;
  const u = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
  for (const cond of [1e2, 1e5, 1e7]) {
    const n = 60, m = 30, nc = n / 3;
    const B = Array.from({ length: n * m }, () => 2 * u() - 1);
    const S = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let v = 0;
      for (let h = 0; h < m; h++) v += B[i * m + h] * B[j * m + h];
      S[i * n + j] = S[j * n + i] = v / m + (i === j ? 4 / cond : 0);
    }
    const tw = translationWeights(Float32Array.from({ length: nc }, () => 0.5 + u()));
    let tr = 0;
    for (let i = 0; i < n; i++) tr += S[i * n + i];
    const a = centrePenalty(1e-6 * tr / n, tw.invW2);
    const g = Float64Array.from({ length: n }, () => Math.fround(u() - 0.5));
    const A = new Float64Array(n * n);
    centreMatrixF64(S, n, tw.w, a, A);
    assert.ok(choleskyLower(A, n));
    const x = new Float64Array(n);
    solveLower(A, n, g, x);
    const ref = refineReference(S, n, tw.w, a, g, A, x);
    assert.ok(ref.steps < 8, `refinement converged (${ref.steps} steps)`);
    const e = centreErrors(x, ref, tw.w);
    assert.ok(e.all < 1e-14 * cond, `f64 error ${e.all} at condition ${cond}`);
    // The reference solves its own matrix: refining it again moves it by nothing.
    const again = refineReference(S, n, tw.w, a, g, A, Float64Array.from(ref.hi));
    let dmax = 0, rmax = 0;
    for (let i = 0; i < n; i++) { dmax = Math.max(dmax, Math.abs((again.hi[i] - ref.hi[i]) + (again.lo[i] - ref.lo[i]))); rmax = Math.max(rmax, Math.abs(ref.hi[i])); }
    assert.ok(dmax / rmax < 1e-24, `a second refinement moves the reference by ${dmax / rmax}`);
  }
});
