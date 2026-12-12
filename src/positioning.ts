// Global positioning outside Ceres: the problem COLMAP's GlobalPositioner hands to an external
// solver (native/entry/web.cc, JSPI builds), and a double-precision reference solver that takes
// the steps Ceres 2.2 takes with SPARSE_SCHUR (docs/gpu-positioning.md).

/** Heap views of a COLMAP module, as the worker sees them. */
export interface Heap {
  HEAPF64: Float64Array;
  HEAPU32: Uint32Array;
}

export interface PositioningProblem {
  centers: Float64Array; // 3 per frame centre
  points: Float64Array; // 3 per point
  scales: Float64Array; // 1 per observation
  obsCenter: Uint32Array;
  obsPoint: Uint32Array;
  obsDir: Float64Array; // 3 per observation, unit ray in the world frame
  obsWeight: Float64Array; // loss weight per observation
  fixedScale: number; // -1 for none
  lossScale: number; // Huber parameter a
  scaleLowerBound: number;
  maxIterations: number;
  functionTolerance: number;
}

const DESC_LENGTH = 15;

/** Copies the problem out of the module's memory (descriptor layout: native/entry/web.cc). */
export function readProblem(m: Heap, descriptor: number): PositioningProblem {
  const d = m.HEAPF64.slice(descriptor / 8, descriptor / 8 + DESC_LENGTH);
  const [nc, np, no] = [d[0], d[1], d[2]];
  const f64 = (addr: number, n: number) => m.HEAPF64.slice(addr / 8, addr / 8 + n);
  const u32 = (addr: number, n: number) => m.HEAPU32.slice(addr / 4, addr / 4 + n);
  return {
    centers: f64(d[8], 3 * nc),
    points: f64(d[9], 3 * np),
    scales: f64(d[10], no),
    obsCenter: u32(d[11], no),
    obsPoint: u32(d[12], no),
    obsDir: f64(d[13], 3 * no),
    obsWeight: f64(d[14], no),
    fixedScale: d[3],
    lossScale: d[4],
    scaleLowerBound: d[5],
    maxIterations: d[6],
    functionTolerance: d[7],
  };
}

/** Writes centres, points and scales back for COLMAP to continue with. */
export function writeSolution(m: Heap, descriptor: number, p: Pick<PositioningProblem, "centers" | "points" | "scales">) {
  const d = m.HEAPF64.subarray(descriptor / 8, descriptor / 8 + DESC_LENGTH);
  m.HEAPF64.set(p.centers, d[8] / 8);
  m.HEAPF64.set(p.points, d[9] / 8);
  m.HEAPF64.set(p.scales, d[10] / 8);
}

/** Cost 1/2 sum w rho(|r|^2), with Huber rho, at the given state. */
export function positioningCost(p: PositioningProblem, c = p.centers, X = p.points, s = p.scales): number {
  const a = p.lossScale, b = a * a;
  let cost = 0;
  for (let k = 0; k < s.length; k++) {
    const i = 3 * p.obsCenter[k], j = 3 * p.obsPoint[k];
    let z = 0;
    for (let e = 0; e < 3; e++) {
      const r = p.obsDir[3 * k + e] - s[k] * (X[j + e] - c[i + e]);
      z += r * r;
    }
    cost += p.obsWeight[k] * (z <= b ? z : 2 * a * Math.sqrt(z) - b);
  }
  return 0.5 * cost;
}

export interface SolveSummary {
  initialCost: number;
  finalCost: number;
  iterations: number;
  successful: number;
  termination: string;
  seconds: { total: number; schur: number; cholesky: number };
}

/**
 * Levenberg-Marquardt with Jacobi scaling, projected Armijo line search and the trust-region
 * updates of Ceres 2.2; each step solved exactly by eliminating the scales, then the points,
 * then a dense Cholesky factorisation of the centre system. Writes the solution into `p`.
 */
export function solvePositioningCpu(p: PositioningProblem, log?: (s: string) => void): SolveSummary {
  const t0 = performance.now();
  const nc = p.centers.length / 3, np = p.points.length / 3, no = p.scales.length;
  const a = p.lossScale, b = a * a, lb = p.scaleLowerBound;
  const fixed = p.fixedScale;
  const n = 3 * nc;
  // Observations by point.
  const ptStart = new Uint32Array(np + 1);
  for (let k = 0; k < no; k++) ptStart[p.obsPoint[k] + 1]++;
  for (let j = 0; j < np; j++) ptStart[j + 1] += ptStart[j];
  const ptObs = new Uint32Array(no);
  { const fill = ptStart.slice(0, np); for (let k = 0; k < no; k++) ptObs[fill[p.obsPoint[k]]++] = k; }

  let c = p.centers.slice(), X = p.points.slice(), s = p.scales.slice();
  // Per-observation state at x: residual r (3), robust weight q.
  const R = new Float64Array(3 * no), Q = new Float64Array(no);
  const evaluate = (c: Float64Array, X: Float64Array, s: Float64Array, withWeights: boolean) => {
    let cost = 0;
    for (let k = 0; k < no; k++) {
      const i = 3 * p.obsCenter[k], j = 3 * p.obsPoint[k];
      let z = 0;
      for (let e = 0; e < 3; e++) {
        const r = p.obsDir[3 * k + e] - s[k] * (X[j + e] - c[i + e]);
        if (withWeights) R[3 * k + e] = r;
        z += r * r;
      }
      const w = p.obsWeight[k];
      cost += w * (z <= b ? z : 2 * a * Math.sqrt(z) - b);
      if (withWeights) Q[k] = w * (z <= b ? 1 : a / Math.sqrt(z));
    }
    return 0.5 * cost;
  };
  // Gradient of the cost (J^T f in original variables) at the state of R, Q.
  const gradient = (c: Float64Array, X: Float64Array, s: Float64Array) => {
    const gc = new Float64Array(3 * nc), gX = new Float64Array(3 * np), gs = new Float64Array(no);
    for (let k = 0; k < no; k++) {
      const i = 3 * p.obsCenter[k], j = 3 * p.obsPoint[k], q = Q[k];
      let ur = 0;
      for (let e = 0; e < 3; e++) {
        const r = R[3 * k + e], u = X[j + e] - c[i + e];
        gc[i + e] += q * s[k] * r;
        gX[j + e] -= q * s[k] * r;
        ur += u * r;
      }
      if (k !== fixed) gs[k] = -q * ur;
    }
    return { gc, gX, gs };
  };
  const project = (v: number) => (v < lb ? lb : v);

  let cost = evaluate(c, X, s, true);
  const initialCost = cost;
  // Jacobi scaling from the iteration-0 Jacobian: sigma = 1 / (1 + |column|).
  const sigC = new Float64Array(nc), sigX = new Float64Array(np), sigS = new Float64Array(no);
  const colNorms = (outC: Float64Array, outX: Float64Array, outS: Float64Array, scaled: boolean) => {
    outC.fill(0); outX.fill(0);
    for (let k = 0; k < no; k++) {
      const ic = p.obsCenter[k], jp = p.obsPoint[k], i = 3 * ic, j = 3 * jp, q = Q[k], sk = s[k];
      const alpha = q * sk * sk;
      outC[ic] += alpha;
      outX[jp] += alpha;
      let uu = 0;
      for (let e = 0; e < 3; e++) { const u = X[j + e] - c[i + e]; uu += u * u; }
      outS[k] = k === fixed ? 0 : q * uu;
    }
    if (scaled) {
      for (let i = 0; i < nc; i++) outC[i] *= sigC[i] * sigC[i];
      for (let j = 0; j < np; j++) outX[j] *= sigX[j] * sigX[j];
      for (let k = 0; k < no; k++) outS[k] *= sigS[k] * sigS[k];
    }
  };
  colNorms(sigC, sigX, sigS, false);
  for (let i = 0; i < nc; i++) sigC[i] = 1 / (1 + Math.sqrt(sigC[i]));
  for (let j = 0; j < np; j++) sigX[j] = 1 / (1 + Math.sqrt(sigX[j]));
  for (let k = 0; k < no; k++) sigS[k] = 1 / (1 + Math.sqrt(sigS[k]));
  const clamp = (v: number) => Math.min(1e32, Math.max(1e-6, v));
  const diagC = new Float64Array(nc), diagX = new Float64Array(np), diagS = new Float64Array(no);
  const refreshDiagonal = () => {
    colNorms(diagC, diagX, diagS, true);
    for (let i = 0; i < nc; i++) diagC[i] = clamp(diagC[i]);
    for (let j = 0; j < np; j++) diagX[j] = clamp(diagX[j]);
    for (let k = 0; k < no; k++) diagS[k] = clamp(diagS[k]);
  };

  let radius = 1e4, decreaseFactor = 2, reuseDiagonal = false;
  let iterations = 0, successful = 0, termination = "NO_CONVERGENCE (maximum iterations)";
  let oneSuccess = false;
  let tSchur = 0, tChol = 0;
  const S = new Float64Array(n * n), gcv = new Float64Array(n);
  const A = new Float64Array(9 * np), gXv = new Float64Array(3 * np);
  const B = new Float64Array(9 * no), hcv = new Float64Array(3 * no), hXv = new Float64Array(3 * no);
  const bsv = new Float64Array(no), gam = new Float64Array(no);

  while (iterations < p.maxIterations) {
    iterations++;
    if (!reuseDiagonal) refreshDiagonal();
    reuseDiagonal = true;
    const ts = performance.now();
    // First elimination (scales), per observation; accumulate centre and point blocks.
    S.fill(0); gcv.fill(0); A.fill(0); gXv.fill(0);
    for (let k = 0; k < no; k++) {
      const ic = p.obsCenter[k], jp = p.obsPoint[k], i = 3 * ic, j = 3 * jp;
      const q = Q[k], sk = s[k], sc = sigC[ic], sx = sigX[jp], ss = sigS[k];
      const alpha = q * sk * sk;
      const u0 = X[j] - c[i], u1 = X[j + 1] - c[i + 1], u2 = X[j + 2] - c[i + 2];
      const r0 = R[3 * k], r1 = R[3 * k + 1], r2 = R[3 * k + 2];
      const free = k !== fixed;
      const g = free ? 1 / (q * ss * ss * (u0 * u0 + u1 * u1 + u2 * u2) + diagS[k] / radius) : 0;
      const hcS = -q * sk * sc * ss, hxS = q * sk * sx * ss; // h_c = hcS u, h_X = hxS u
      const bs = -q * ss * (u0 * r0 + u1 * r1 + u2 * r2);
      gam[k] = g; bsv[k] = bs;
      const u = [u0, u1, u2], r = [r0, r1, r2];
      for (let e = 0; e < 3; e++) {
        hcv[3 * k + e] = hcS * u[e];
        hXv[3 * k + e] = hxS * u[e];
        gcv[i + e] += q * sk * sc * r[e] - g * hcS * u[e] * bs;
        gXv[j + e] += -q * sk * sx * r[e] - g * hxS * u[e] * bs;
        for (let f = 0; f < 3; f++) {
          const uu = u[e] * u[f], id = e === f ? 1 : 0;
          S[(i + e) * n + i + f] += alpha * sc * sc * id - g * hcS * hcS * uu;
          A[9 * jp + 3 * e + f] += alpha * sx * sx * id - g * hxS * hxS * uu;
          B[9 * k + 3 * e + f] = -alpha * sc * sx * id - g * hcS * hxS * uu;
        }
      }
    }
    for (let ic = 0; ic < nc; ic++) for (let e = 0; e < 3; e++) S[(3 * ic + e) * n + 3 * ic + e] += diagC[ic] / radius;
    // Second elimination (points): S -= B A^-1 B^T over each track.
    const Ainv = new Float64Array(9 * np);
    for (let jp = 0; jp < np; jp++) {
      const o = 9 * jp, m = A, dX = diagX[jp] / radius;
      const a00 = m[o] + dX, a01 = m[o + 1], a02 = m[o + 2], a11 = m[o + 4] + dX, a12 = m[o + 5], a22 = m[o + 8] + dX;
      const c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
      const det = a00 * c00 + a01 * c01 + a02 * c02;
      const inv = [c00, c01, c02, c01, a00 * a22 - a02 * a02, a01 * a02 - a00 * a12, c02, a01 * a02 - a00 * a12, a00 * a11 - a01 * a01];
      for (let e = 0; e < 9; e++) Ainv[o + e] = inv[e] / det;
      const E: number[][] = [];
      for (let t = ptStart[jp]; t < ptStart[jp + 1]; t++) {
        const k = ptObs[t], Ek = new Array(9).fill(0);
        for (let e = 0; e < 3; e++) for (let f = 0; f < 3; f++) {
          let v = 0;
          for (let h = 0; h < 3; h++) v += B[9 * k + 3 * e + h] * Ainv[o + 3 * h + f];
          Ek[3 * e + f] = v;
        }
        E.push(Ek);
        const i = 3 * p.obsCenter[k];
        for (let e = 0; e < 3; e++) gcv[i + e] -= Ek[3 * e] * gXv[3 * jp] + Ek[3 * e + 1] * gXv[3 * jp + 1] + Ek[3 * e + 2] * gXv[3 * jp + 2];
      }
      for (let ta = 0; ta < E.length; ta++) {
        const ia = 3 * p.obsCenter[ptObs[ptStart[jp] + ta]], Ea = E[ta];
        for (let tb = 0; tb < E.length; tb++) {
          const kb = ptObs[ptStart[jp] + tb], ib = 3 * p.obsCenter[kb];
          for (let e = 0; e < 3; e++) for (let f = 0; f < 3; f++) {
            // (E_a B_b^T)[e][f] = sum_h E_a[e][h] B_b[f][h]
            S[(ia + e) * n + ib + f] -= Ea[3 * e] * B[9 * kb + 3 * f] + Ea[3 * e + 1] * B[9 * kb + 3 * f + 1] + Ea[3 * e + 2] * B[9 * kb + 3 * f + 2];
          }
        }
      }
    }
    const tc = performance.now();
    tSchur += tc - ts;
    // Dense Cholesky of S (lower, in place), then S y_c = g_c.
    let ok = true;
    for (let col = 0; col < n && ok; col++) {
      let d = S[col * n + col];
      for (let h = 0; h < col; h++) d -= S[col * n + h] * S[col * n + h];
      if (!(d > 0)) { ok = false; break; }
      const l = Math.sqrt(d);
      S[col * n + col] = l;
      for (let row = col + 1; row < n; row++) {
        let v = S[row * n + col];
        const rr = row * n, cc = col * n;
        for (let h = 0; h < col; h++) v -= S[rr + h] * S[cc + h];
        S[row * n + col] = v / l;
      }
    }
    const yc = new Float64Array(n);
    if (ok) {
      for (let row = 0; row < n; row++) { let v = gcv[row]; for (let h = 0; h < row; h++) v -= S[row * n + h] * yc[h]; yc[row] = v / S[row * n + row]; }
      for (let row = n - 1; row >= 0; row--) { let v = yc[row]; for (let h = row + 1; h < n; h++) v -= S[h * n + row] * yc[h]; yc[row] = v / S[row * n + row]; }
    }
    tChol += performance.now() - tc;
    // Back-substitution for points and scales; scaled step dy = -y; model decrease.
    const yX = new Float64Array(3 * np);
    for (let jp = 0; jp < np; jp++) {
      const v = [gXv[3 * jp], gXv[3 * jp + 1], gXv[3 * jp + 2]];
      for (let t = ptStart[jp]; t < ptStart[jp + 1]; t++) {
        const k = ptObs[t], i = 3 * p.obsCenter[k];
        for (let f = 0; f < 3; f++) v[f] -= B[9 * k + f] * yc[i] + B[9 * k + 3 + f] * yc[i + 1] + B[9 * k + 6 + f] * yc[i + 2];
      }
      for (let e = 0; e < 3; e++) yX[3 * jp + e] = Ainv[9 * jp + 3 * e] * v[0] + Ainv[9 * jp + 3 * e + 1] * v[1] + Ainv[9 * jp + 3 * e + 2] * v[2];
    }
    const dc = new Float64Array(3 * nc), dX = new Float64Array(3 * np), ds = new Float64Array(no);
    for (let ic = 0; ic < nc; ic++) for (let e = 0; e < 3; e++) dc[3 * ic + e] = -sigC[ic] * yc[3 * ic + e];
    for (let jp = 0; jp < np; jp++) for (let e = 0; e < 3; e++) dX[3 * jp + e] = -sigX[jp] * yX[3 * jp + e];
    let model = 0;
    for (let k = 0; k < no; k++) {
      const ic = p.obsCenter[k], jp = p.obsPoint[k], i = 3 * ic, j = 3 * jp;
      let ys = 0;
      if (k !== fixed) {
        ys = gam[k] * (bsv[k] - (hcv[3 * k] * yc[i] + hcv[3 * k + 1] * yc[i + 1] + hcv[3 * k + 2] * yc[i + 2])
          - (hXv[3 * k] * yX[j] + hXv[3 * k + 1] * yX[j + 1] + hXv[3 * k + 2] * yX[j + 2]));
        ds[k] = -sigS[k] * ys;
      }
      // Model residual J * delta in the corrected Jacobian: sqrt(q) (s (dc - dX) - u ds).
      const q = Q[k], sq = Math.sqrt(q), sk = s[k];
      for (let e = 0; e < 3; e++) {
        const u = X[j + e] - c[i + e];
        const mr = sq * (sk * (dc[i + e] - dX[j + e]) - u * ds[k]);
        model -= mr * (sq * R[3 * k + e] + mr / 2);
      }
    }
    if (!ok || !(model > 0)) {
      radius /= decreaseFactor; decreaseFactor *= 2;
      if (radius < 1e-32) { termination = "CONVERGENCE (minimum trust region radius)"; break; }
      continue;
    }
    // Projected Armijo line search along the step (cubic interpolation, Ceres defaults).
    const { gc, gX, gs } = gradient(c, X, s);
    let slope0 = 0;
    for (let e = 0; e < gc.length; e++) slope0 += gc[e] * dc[e];
    for (let e = 0; e < gX.length; e++) slope0 += gX[e] * dX[e];
    for (let k = 0; k < no; k++) slope0 += gs[k] * ds[k];
    const trial = (alpha: number) => {
      const c2 = c.map((v, e) => v + alpha * dc[e]), X2 = X.map((v, e) => v + alpha * dX[e]);
      const s2 = s.map((v, k) => (k === fixed ? v : project(v + alpha * ds[k])));
      return { c2, X2, s2, f: evaluate(c2, X2, s2, false) };
    };
    let step = 1, best = trial(1);
    if (slope0 < 0) {
      let prevStep = 0, prevF = cost;
      for (let it = 0; it < 20 && best.f > cost + 1e-4 * step * slope0; it++) {
        // Quadratic through (0, cost, slope0) and (step, f); contraction in [1e-3, 0.6] of the step.
        let next = -slope0 * step * step / (2 * (best.f - cost - slope0 * step));
        if (prevStep > 0) {
          // Cubic through the last two trial points and the start.
          const d1 = best.f - cost - slope0 * step, d2 = prevF - cost - slope0 * prevStep;
          const den = step * step * prevStep * prevStep * (step - prevStep);
          const ca = (prevStep * prevStep * d1 - step * step * d2) / den;
          const cb = (-prevStep * prevStep * prevStep * d1 + step * step * step * d2) / den;
          const disc = cb * cb - 3 * ca * slope0;
          if (ca !== 0 && disc >= 0) next = (-cb + Math.sqrt(disc)) / (3 * ca);
        }
        if (!Number.isFinite(next)) next = 0.5 * step;
        next = Math.min(0.6 * step, Math.max(1e-3 * step, next));
        prevStep = step; prevF = best.f;
        step = next;
        best = trial(step);
      }
    }
    const candCost = best.f;
    // Ceres' tests, in its order.
    if (oneSuccess) {
      let xn = 0, dn = 0;
      for (const [v, w] of [[c, best.c2], [X, best.X2], [s, best.s2]] as const)
        for (let e = 0; e < v.length; e++) { xn += v[e] * v[e]; dn += (w[e] - v[e]) ** 2; }
      if (Math.sqrt(dn) <= 1e-8 * (Math.sqrt(xn) + 1e-8)) { termination = "CONVERGENCE (parameter tolerance)"; break; }
    }
    if (Math.abs(cost - candCost) <= p.functionTolerance * cost) { termination = "CONVERGENCE (function tolerance)"; break; }
    const quality = (cost - candCost) / model;
    if (quality > 1e-3) {
      c = best.c2; X = best.X2; s = best.s2;
      cost = evaluate(c, X, s, true);
      successful++; oneSuccess = true;
      radius = Math.min(1e16, radius / Math.max(1 / 3, 1 - (2 * quality - 1) ** 3));
      decreaseFactor = 2; reuseDiagonal = false;
    } else {
      radius /= decreaseFactor; decreaseFactor *= 2;
    }
    if (radius < 1e-32) { termination = "CONVERGENCE (minimum trust region radius)"; break; }
    log?.(`positioning ${iterations}: cost ${cost.toExponential(6)}, quality ${quality.toFixed(3)}, radius ${radius.toExponential(2)}, step ${step.toFixed(3)}`);
  }
  p.centers.set(c); p.points.set(X); p.scales.set(s);
  return {
    initialCost, finalCost: cost, iterations, successful, termination,
    seconds: { total: (performance.now() - t0) / 1000, schur: tSchur / 1000, cholesky: tChol / 1000 },
  };
}

/**
 * The external solver of the JSPI workers: reads the problem from the module, solves it and
 * writes the solution back. Declines (false) if the solve fails, so that Ceres takes over.
 */
export async function solveInWorker(m: Heap, descriptor: number, log: (line: string) => void): Promise<boolean> {
  const p = readProblem(m, descriptor);
  log(`external positioning: ${p.centers.length / 3} centres, ${p.points.length / 3} points, ${p.scales.length} observations`);
  const r = solvePositioningCpu(p);
  log(`external positioning (CPU reference): cost ${r.initialCost.toExponential(6)} -> ${r.finalCost.toExponential(6)}, ` +
    `${r.iterations} iterations (${r.successful} successful), ${r.termination}, ${r.seconds.total.toFixed(1)} s ` +
    `(Schur ${r.seconds.schur.toFixed(1)} s, Cholesky ${r.seconds.cholesky.toFixed(1)} s)`);
  if (!Number.isFinite(r.finalCost)) return false;
  writeSolution(m, descriptor, p);
  return true;
}
