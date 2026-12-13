// Bundle adjustment outside Ceres: the problem COLMAP's ExternalBundleAdjuster hands to an
// external solver (native/patches/colmap-external-bundle-adjuster.patch, native/entry/web.cc),
// and a double-precision reference solver that takes the steps Ceres 2.2 takes with its
// Levenberg-Marquardt trust region and an exact Schur-complement linear solver
// (docs/gpu-bundle-adjustment.md).
export const CameraModel = { SimplePinhole: 0, Pinhole: 1, SimpleRadial: 2, Radial: 3 };
export const Loss = { Trivial: 0, SoftL1: 1, Cauchy: 2, Huber: 3 };
export const FrameMode = { Variable: 0, Constant: 1, ConstantRotation: 2 };
export const Termination = { Convergence: 0, NoConvergence: 1, Failure: 2 };
export const BUNDLE_DESCRIPTOR = 36;
/** Copies the problem out of the module's memory (descriptor layout: native/entry/web.cc). */
export function readBundleProblem(m, descriptor) {
    const d = m.HEAPF64.slice(descriptor / 8, descriptor / 8 + BUNDLE_DESCRIPTOR);
    const [nf, nc, np, no, nparams] = [d[0], d[1], d[2], d[3], d[4]];
    const f64 = (addr, n) => m.HEAPF64.slice(addr / 8, addr / 8 + n);
    const i32 = (addr, n) => m.HEAP32.slice(addr / 4, addr / 4 + n);
    const u32 = (addr, n) => m.HEAPU32.slice(addr / 4, addr / 4 + n);
    const u8 = (addr, n) => m.HEAPU8.slice(addr, addr + n);
    return {
        frames: f64(d[19], 7 * nf), frameMode: i32(d[20], nf), frameFixed: i32(d[21], nf),
        cameraModel: i32(d[22], nc), cameraOffset: i32(d[23], nc + 1), cameraParams: f64(d[24], nparams),
        cameraVariable: u8(d[25], nparams), points: f64(d[26], 3 * np), pointConstant: u8(d[27], np),
        obsFrame: u32(d[28], no), obsCamera: u32(d[29], no), obsPoint: u32(d[30], no), obsXy: f64(d[31], 2 * no),
        loss: d[5], lossScale: d[6], maxIterations: d[7], functionTolerance: d[8], gradientTolerance: d[9],
        parameterTolerance: d[10], maxInvalidSteps: d[11], initialRadius: d[12], maxRadius: d[13], minRadius: d[14],
        minRelativeDecrease: d[15], minDiagonal: d[16], maxDiagonal: d[17], jacobiScaling: d[18] > 0,
    };
}
/** Writes the solution and the summary for COLMAP to continue with. */
export function writeBundleSolution(m, descriptor, p, s) {
    const d = m.HEAPF64.subarray(descriptor / 8, descriptor / 8 + BUNDLE_DESCRIPTOR);
    m.HEAPF64.set(p.frames, d[19] / 8);
    m.HEAPF64.set(p.cameraParams, d[24] / 8);
    m.HEAPF64.set(p.points, d[26] / 8);
    d[32] = s.termination;
    d[33] = s.initialCost;
    d[34] = s.finalCost;
    d[35] = s.iterations;
}
/** Ceres' robust losses: rho(s), rho'(s), rho''(s) at s = |r|^2. */
export function lossRho(loss, a, s, out) {
    const b = a * a, c = 1 / b, min = 2.2250738585072014e-308;
    switch (loss) {
        case Loss.Huber:
            if (s > b) {
                const r = Math.sqrt(s);
                out[0] = 2 * a * r - b;
                out[1] = Math.max(min, a / r);
                out[2] = -out[1] / (2 * s);
            }
            else {
                out[0] = s;
                out[1] = 1;
                out[2] = 0;
            }
            return;
        case Loss.Cauchy: {
            const sum = 1 + s * c, inv = 1 / sum;
            out[0] = b * Math.log(sum);
            out[1] = Math.max(min, inv);
            out[2] = -c * inv * inv;
            return;
        }
        case Loss.SoftL1: {
            const sum = 1 + s * c, tmp = Math.sqrt(sum);
            out[0] = 2 * b * (tmp - 1);
            out[1] = Math.max(min, 1 / tmp);
            out[2] = -(c * out[1]) / (2 * sum);
            return;
        }
        default:
            out[0] = s;
            out[1] = 1;
            out[2] = 0;
    }
}
/** Rotation matrix of a quaternion (x, y, z, w) as Eigen's toRotationMatrix computes it. */
export function quaternionMatrix(q, o, M) {
    const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3];
    const tx = 2 * x, ty = 2 * y, tz = 2 * z;
    const twx = tx * w, twy = ty * w, twz = tz * w, txx = tx * x, txy = ty * x, txz = tz * x;
    const tyy = ty * y, tyz = tz * y, tzz = tz * z;
    M[0] = 1 - (tyy + tzz);
    M[1] = txy - twz;
    M[2] = txz + twy;
    M[3] = txy + twz;
    M[4] = 1 - (txx + tzz);
    M[5] = tyz - twx;
    M[6] = txz - twy;
    M[7] = tyz + twx;
    M[8] = 1 - (txx + tyy);
}
/** Eigen's quaternion * vector: v + 2w (u x v) + u x (2 u x v). */
function rotate(q, o, v0, v1, v2, out) {
    const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3];
    let u0 = y * v2 - z * v1, u1 = z * v0 - x * v2, u2 = x * v1 - y * v0;
    u0 += u0;
    u1 += u1;
    u2 += u2;
    out[0] = v0 + w * u0 + (y * u2 - z * u1);
    out[1] = v1 + w * u1 + (z * u0 - x * u2);
    out[2] = v2 + w * u2 + (x * u1 - y * u0);
}
/** Ceres' EigenQuaternionManifold::Plus: q_delta(delta) * q, left multiplication, no normalisation. */
export function quaternionPlus(q, o, d0, d1, d2, out, oo) {
    const n = Math.hypot(d0, d1, d2);
    const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3];
    if (n === 0) {
        out[oo] = x;
        out[oo + 1] = y;
        out[oo + 2] = z;
        out[oo + 3] = w;
        return;
    }
    const s = Math.sin(n) / n, dw = Math.cos(n), dx = s * d0, dy = s * d1, dz = s * d2;
    out[oo + 3] = dw * w - dx * x - dy * y - dz * z;
    out[oo] = dw * x + dx * w + dy * z - dz * y;
    out[oo + 1] = dw * y + dy * w + dz * x - dx * z;
    out[oo + 2] = dw * z + dz * w + dx * y - dy * x;
}
export function bundleLayout(p) {
    const nf = p.frameMode.length, nc = p.cameraModel.length, np = p.pointConstant.length, no = p.obsPoint.length;
    const frameOffset = new Int32Array(nf), frameCols = [];
    let n = 0;
    for (let f = 0; f < nf; f++) {
        const mode = p.frameMode[f];
        let cols = mode === FrameMode.Variable ? [0, 1, 2, 3, 4, 5] : mode === FrameMode.ConstantRotation ? [3, 4, 5] : [];
        if (cols.length && p.frameFixed[f] >= 0)
            cols = cols.filter((c) => c !== 3 + p.frameFixed[f]);
        frameOffset[f] = n;
        frameCols.push(cols);
        n += cols.length;
    }
    const cameraOffset = new Int32Array(nc), cameraCols = [];
    for (let c = 0; c < nc; c++) {
        const cols = [];
        for (let i = 0; i < p.cameraOffset[c + 1] - p.cameraOffset[c]; i++)
            if (p.cameraVariable[p.cameraOffset[c] + i])
                cols.push(i);
        cameraOffset[c] = n;
        cameraCols.push(cols);
        n += cols.length;
    }
    const included = new Uint8Array(no);
    const pointStart = new Uint32Array(np + 1);
    for (let k = 0; k < no; k++) {
        const pt = p.obsPoint[k];
        included[k] = !p.pointConstant[pt] || frameCols[p.obsFrame[k]].length > 0 || cameraCols[p.obsCamera[k]].length > 0 ? 1 : 0;
        if (included[k] && !p.pointConstant[pt])
            pointStart[pt + 1]++;
    }
    for (let j = 0; j < np; j++)
        pointStart[j + 1] += pointStart[j];
    const pointObs = new Uint32Array(pointStart[np]);
    const fill = pointStart.slice(0, np);
    for (let k = 0; k < no; k++)
        if (included[k] && !p.pointConstant[p.obsPoint[k]])
            pointObs[fill[p.obsPoint[k]]++] = k;
    return { frameOffset, frameCols, cameraOffset, cameraCols, n, included, pointStart, pointObs };
}
const EPS = 2.220446049250313e-16;
/**
 * One observation's residual (2) and, with `jac`, the Jacobians of the raw residual with respect
 * to the point (2x3, row-major), the frame's six tangent components (2x6) and the camera's
 * parameters (2 x number of parameters). Returns false if the point has no projectable depth
 * (residual and Jacobians zero, as in COLMAP's cost functors).
 */
export function observe(p, k, frames, params, points, r, jac) {
    const f = p.obsFrame[k], c = p.obsCamera[k], j = 3 * p.obsPoint[k], o = 7 * f;
    const X0 = points[j], X1 = points[j + 1], X2 = points[j + 2];
    const M = [0, 0, 0, 0, 0, 0, 0, 0, 0], Pc = [0, 0, 0];
    quaternionMatrix(frames, o, M);
    if (p.frameMode[f] === FrameMode.Constant) {
        Pc[0] = M[0] * X0 + M[1] * X1 + M[2] * X2 + frames[o + 4];
        Pc[1] = M[3] * X0 + M[4] * X1 + M[5] * X2 + frames[o + 5];
        Pc[2] = M[6] * X0 + M[7] * X1 + M[8] * X2 + frames[o + 6];
    }
    else {
        rotate(frames, o, X0, X1, X2, Pc);
        Pc[0] += frames[o + 4];
        Pc[1] += frames[o + 5];
        Pc[2] += frames[o + 6];
    }
    const nparams = p.cameraOffset[c + 1] - p.cameraOffset[c];
    if (!(Pc[2] >= EPS)) {
        r[0] = 0;
        r[1] = 0;
        if (jac) {
            jac.P.fill(0);
            jac.F.fill(0);
            jac.C.length = 2 * nparams;
            jac.C.fill(0);
        }
        return false;
    }
    const co = p.cameraOffset[c], model = p.cameraModel[c];
    const iz = 1 / Pc[2], u = Pc[0] * iz, v = Pc[1] * iz;
    // Distortion factor 1 + d and its derivatives along u and v.
    let fx, fy, cx, cy, g = 1, gu = 0, gv = 0;
    const r2 = u * u + v * v;
    if (model === CameraModel.Pinhole) {
        fx = params[co];
        fy = params[co + 1];
        cx = params[co + 2];
        cy = params[co + 3];
    }
    else {
        fx = fy = params[co];
        cx = params[co + 1];
        cy = params[co + 2];
    }
    if (model === CameraModel.SimpleRadial) {
        const k1 = params[co + 3];
        g = 1 + k1 * r2;
        gu = 2 * k1 * u;
        gv = 2 * k1 * v;
    }
    else if (model === CameraModel.Radial) {
        const k1 = params[co + 3], k2 = params[co + 4];
        g = 1 + k1 * r2 + k2 * r2 * r2;
        gu = 2 * u * (k1 + 2 * k2 * r2);
        gv = 2 * v * (k1 + 2 * k2 * r2);
    }
    if (model === CameraModel.SimpleRadial || model === CameraModel.Radial) {
        // COLMAP: du = u (k r^2), x = u + du, then f x + c.
        const du = u * (g - 1), dv = v * (g - 1);
        r[0] = fx * (u + du) + cx - p.obsXy[2 * k];
        r[1] = fy * (v + dv) + cy - p.obsXy[2 * k + 1];
    }
    else {
        r[0] = (fx * Pc[0]) / Pc[2] + cx - p.obsXy[2 * k];
        r[1] = (fy * Pc[1]) / Pc[2] + cy - p.obsXy[2 * k + 1];
    }
    if (!jac)
        return true;
    // d(x, y)/d(u, v) of the distorted point, then by the focal lengths.
    const a00 = fx * (g + u * gu), a01 = fx * u * gv, a10 = fy * v * gu, a11 = fy * (g + v * gv);
    // d(u, v)/dPc.
    const du0 = iz, du2 = -u * iz, dv1 = iz, dv2 = -v * iz;
    const A = [a00 * du0, a01 * dv1, a00 * du2 + a01 * dv2, a10 * du0, a11 * dv1, a10 * du2 + a11 * dv2];
    // Point: A M.
    for (let e = 0; e < 2; e++)
        for (let h = 0; h < 3; h++)
            jac.P[3 * e + h] = A[3 * e] * M[h] + A[3 * e + 1] * M[3 + h] + A[3 * e + 2] * M[6 + h];
    // Frame: rotation -2 A [M X]x, translation A.
    const y0 = Pc[0] - frames[o + 4], y1 = Pc[1] - frames[o + 5], y2 = Pc[2] - frames[o + 6];
    for (let e = 0; e < 2; e++) {
        const b0 = A[3 * e], b1 = A[3 * e + 1], b2 = A[3 * e + 2];
        // row b times -2 [y]x: [y]x = [[0,-y2,y1],[y2,0,-y0],[-y1,y0,0]]
        jac.F[6 * e] = -2 * (b1 * y2 - b2 * y1);
        jac.F[6 * e + 1] = -2 * (b2 * y0 - b0 * y2);
        jac.F[6 * e + 2] = -2 * (b0 * y1 - b1 * y0);
        jac.F[6 * e + 3] = b0;
        jac.F[6 * e + 4] = b1;
        jac.F[6 * e + 5] = b2;
    }
    // Camera parameters.
    jac.C.length = 2 * nparams;
    jac.C.fill(0);
    const xd = u * g, yd = v * g;
    if (model === CameraModel.Pinhole) {
        jac.C[0] = xd;
        jac.C[nparams + 1] = yd;
        jac.C[2] = 1;
        jac.C[nparams + 3] = 1;
    }
    else {
        jac.C[0] = xd;
        jac.C[nparams] = yd;
        jac.C[1] = 1;
        jac.C[nparams + 2] = 1;
        if (model === CameraModel.SimpleRadial) {
            jac.C[3] = fx * u * r2;
            jac.C[nparams + 3] = fy * v * r2;
        }
        else if (model === CameraModel.Radial) {
            jac.C[3] = fx * u * r2;
            jac.C[nparams + 3] = fy * v * r2;
            jac.C[4] = fx * u * r2 * r2;
            jac.C[nparams + 4] = fy * v * r2 * r2;
        }
    }
    return true;
}
/** Ceres' cost of the problem at a state: the reduced problem's, and the constant residuals'. */
export function bundleCost(p, L, frames = p.frames, params = p.cameraParams, points = p.points) {
    const r = [0, 0], rho = [0, 0, 0];
    let reduced = 0, fixed = 0;
    for (let k = 0; k < p.obsPoint.length; k++) {
        observe(p, k, frames, params, points, r);
        lossRho(p.loss, p.lossScale, r[0] * r[0] + r[1] * r[1], rho);
        if (L.included[k])
            reduced += 0.5 * rho[0];
        else
            fixed += 0.5 * rho[0];
    }
    return { reduced, fixed };
}
/** Ceres' Plus on every variable block: x + delta (tangent, by layout) into the out arrays. */
export function bundlePlus(p, L, frames, params, points, deltaC, deltaP, outF, outC, outP) {
    outF.set(frames);
    outC.set(params);
    outP.set(points);
    for (let f = 0; f < L.frameCols.length; f++) {
        const cols = L.frameCols[f];
        if (!cols.length)
            continue;
        const d = [0, 0, 0, 0, 0, 0];
        cols.forEach((col, i) => { d[col] = deltaC[L.frameOffset[f] + i]; });
        if (p.frameMode[f] === FrameMode.Variable)
            quaternionPlus(frames, 7 * f, d[0], d[1], d[2], outF, 7 * f);
        for (let e = 0; e < 3; e++)
            outF[7 * f + 4 + e] = frames[7 * f + 4 + e] + d[3 + e];
    }
    for (let c = 0; c < L.cameraCols.length; c++)
        L.cameraCols[c].forEach((i, t) => { outC[p.cameraOffset[c] + i] = params[p.cameraOffset[c] + i] + deltaC[L.cameraOffset[c] + t]; });
    for (let j = 0; j < p.pointConstant.length; j++)
        if (!p.pointConstant[j])
            for (let e = 0; e < 3; e++)
                outP[3 * j + e] = points[3 * j + e] + deltaP[3 * j + e];
}
/**
 * Ambient-space norms over the variable blocks (Ceres' reduced parameter vector): of x, and of
 * x - y for another state y (the step, or Plus(x, -gradient)); max and Euclidean.
 */
export function ambientNorms(p, L, f1, c1, x1, f2, c2, x2) {
    let xx = 0, dd = 0, dmax = 0;
    const add = (a, b) => { xx += a * a; const d = a - b; dd += d * d; dmax = Math.max(dmax, Math.abs(d)); };
    for (let f = 0; f < L.frameCols.length; f++)
        if (L.frameCols[f].length)
            for (let e = 0; e < 7; e++)
                add(f1[7 * f + e], f2[7 * f + e]);
    for (let c = 0; c < L.cameraCols.length; c++)
        if (L.cameraCols[c].length)
            for (let i = p.cameraOffset[c]; i < p.cameraOffset[c + 1]; i++)
                add(c1[i], c2[i]);
    for (let j = 0; j < p.pointConstant.length; j++)
        if (!p.pointConstant[j])
            for (let e = 0; e < 3; e++)
                add(x1[3 * j + e], x2[3 * j + e]);
    return { xNorm: Math.sqrt(xx), dNorm: Math.sqrt(dd), dMax: dmax };
}
/** Dense Cholesky (lower, in place, row-major n x n); false if not positive definite. */
export function choleskyInPlace(S, n) {
    for (let col = 0; col < n; col++) {
        const cc = col * n;
        let d = S[cc + col];
        for (let h = 0; h < col; h++)
            d -= S[cc + h] * S[cc + h];
        if (!(d > 0))
            return false;
        const l = Math.sqrt(d);
        S[cc + col] = l;
        for (let row = col + 1; row < n; row++) {
            const rr = row * n;
            let v = S[rr + col];
            for (let h = 0; h < col; h++)
                v -= S[rr + h] * S[cc + h];
            S[rr + col] = v / l;
        }
    }
    return true;
}
export function choleskySolve(L, n, b) {
    const y = new Float64Array(n);
    for (let row = 0; row < n; row++) {
        let v = b[row];
        for (let h = 0; h < row; h++)
            v -= L[row * n + h] * y[h];
        y[row] = v / L[row * n + row];
    }
    for (let row = n - 1; row >= 0; row--) {
        let v = y[row];
        for (let h = row + 1; h < n; h++)
            v -= L[h * n + row] * y[h];
        y[row] = v / L[row * n + row];
    }
    return y;
}
/** Inverse of a symmetric 3x3 (row-major) by cofactors; null if singular. */
function inverse3(a, o, out, oo) {
    const a00 = a[o], a01 = a[o + 1], a02 = a[o + 2], a11 = a[o + 4], a12 = a[o + 5], a22 = a[o + 8];
    const c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
    const det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(Math.abs(det) > 0) || !Number.isFinite(det))
        return false;
    const inv = [c00, c01, c02, c01, a00 * a22 - a02 * a02, a01 * a02 - a00 * a12, c02, a01 * a02 - a00 * a12, a00 * a11 - a01 * a01];
    for (let e = 0; e < 9; e++)
        out[oo + e] = inv[e] / det;
    return true;
}
/**
 * Levenberg-Marquardt as Ceres 2.2's trust-region minimiser runs it (Jacobi scaling from
 * iteration zero, the LM diagonal clamped and refreshed after each successful step, step
 * validity from the model, Ceres' tests in its order), each step solved exactly by eliminating
 * the points and factorising the reduced camera system. Writes the solution into `p`.
 */
export function solveBundleCpu(p, log) {
    const t0 = performance.now();
    const L = bundleLayout(p);
    const no = p.obsPoint.length, np = p.pointConstant.length, n = L.n;
    let tEval = 0, tAsm = 0, tSolve = 0;
    let frames = p.frames.slice(), params = p.cameraParams.slice(), points = p.points.slice();
    // Corrected residuals and Jacobians at x, for included observations.
    const R = new Float64Array(2 * no), JP = new Float64Array(6 * no), JF = new Float64Array(12 * no);
    const maxParams = Math.max(1, ...Array.from({ length: p.cameraModel.length }, (_, c) => p.cameraOffset[c + 1] - p.cameraOffset[c]));
    const JC = new Float64Array(2 * maxParams * no);
    const r = [0, 0], rho = [0, 0, 0], jac = { P: [0, 0, 0, 0, 0, 0], F: new Array(12).fill(0), C: [] };
    let fixedCost = 0;
    const evaluate = () => {
        const te = performance.now();
        let cost = 0;
        fixedCost = 0;
        for (let k = 0; k < no; k++) {
            observe(p, k, frames, params, points, r, jac);
            const s = r[0] * r[0] + r[1] * r[1];
            lossRho(p.loss, p.lossScale, s, rho);
            if (!L.included[k]) {
                fixedCost += 0.5 * rho[0];
                continue;
            }
            cost += 0.5 * rho[0];
            const sr = Math.sqrt(rho[1]);
            R[2 * k] = sr * r[0];
            R[2 * k + 1] = sr * r[1];
            for (let e = 0; e < 6; e++)
                JP[6 * k + e] = sr * jac.P[e];
            for (let e = 0; e < 12; e++)
                JF[12 * k + e] = sr * jac.F[e];
            for (let e = 0; e < jac.C.length; e++)
                JC[2 * maxParams * k + e] = sr * jac.C[e];
        }
        tEval += performance.now() - te;
        return cost;
    };
    // Per included observation: the columns of the reduced system it touches and their Jacobian
    // entries (row 0, row 1), unscaled.
    const columns = (k, out) => {
        out.idx.length = 0;
        out.j0.length = 0;
        out.j1.length = 0;
        const f = p.obsFrame[k], c = p.obsCamera[k], np_ = p.cameraOffset[c + 1] - p.cameraOffset[c];
        L.frameCols[f].forEach((col, i) => { out.idx.push(L.frameOffset[f] + i); out.j0.push(JF[12 * k + col]); out.j1.push(JF[12 * k + 6 + col]); });
        L.cameraCols[c].forEach((par, i) => {
            out.idx.push(L.cameraOffset[c] + i);
            out.j0.push(JC[2 * maxParams * k + par]);
            out.j1.push(JC[2 * maxParams * k + np_ + par]);
        });
    };
    const cols = { idx: [], j0: [], j1: [] };
    let cost = evaluate();
    const initialCost = cost + fixedCost;
    // Jacobi scaling from the iteration-zero Jacobian.
    const scaleC = new Float64Array(n).fill(1), scaleP = new Float64Array(3 * np).fill(1);
    const colNorms = (outC, outP) => {
        outC.fill(0);
        outP.fill(0);
        for (let k = 0; k < no; k++) {
            if (!L.included[k])
                continue;
            columns(k, cols);
            cols.idx.forEach((i, t) => { outC[i] += (cols.j0[t] ** 2 + cols.j1[t] ** 2) * scaleC[i] * scaleC[i]; });
            const j = p.obsPoint[k];
            if (!p.pointConstant[j])
                for (let e = 0; e < 3; e++)
                    outP[3 * j + e] += (JP[6 * k + e] ** 2 + JP[6 * k + 3 + e] ** 2) * scaleP[3 * j + e] ** 2;
        }
    };
    if (p.jacobiScaling) {
        // Squared column norms of the unscaled Jacobian (the scaling is still one).
        const cC = new Float64Array(n), cP = new Float64Array(3 * np);
        colNorms(cC, cP);
        for (let i = 0; i < n; i++)
            scaleC[i] = 1 / (1 + Math.sqrt(cC[i]));
        for (let i = 0; i < 3 * np; i++)
            scaleP[i] = 1 / (1 + Math.sqrt(cP[i]));
    }
    // Gradient (tangent, unscaled) and Ceres' gradient max norm |x - Plus(x, -g)|.
    const gradientNorm = () => {
        const gC = new Float64Array(n), gP = new Float64Array(3 * np);
        for (let k = 0; k < no; k++) {
            if (!L.included[k])
                continue;
            columns(k, cols);
            cols.idx.forEach((i, t) => { gC[i] -= cols.j0[t] * R[2 * k] + cols.j1[t] * R[2 * k + 1]; });
            const j = p.obsPoint[k];
            if (!p.pointConstant[j])
                for (let e = 0; e < 3; e++)
                    gP[3 * j + e] -= JP[6 * k + e] * R[2 * k] + JP[6 * k + 3 + e] * R[2 * k + 1];
        }
        const f2 = new Float64Array(frames.length), c2 = new Float64Array(params.length), x2 = new Float64Array(points.length);
        bundlePlus(p, L, frames, params, points, gC, gP, f2, c2, x2);
        return ambientNorms(p, L, frames, params, points, f2, c2, x2).dMax;
    };
    let radius = p.initialRadius, decreaseFactor = 2, reuseDiagonal = false;
    const diagC = new Float64Array(n), diagP = new Float64Array(3 * np);
    let iterations = 0, successful = 1, invalid = 0, oneSuccess = false;
    let termination = Termination.NoConvergence, message = "maximum iterations";
    let lastSuccessful = true;
    let gMax = gradientNorm();
    const S = new Float64Array(n * n), bC = new Float64Array(n);
    const H = new Float64Array(9 * np), bP = new Float64Array(3 * np), Hinv = new Float64Array(9 * np);
    const W = new Float64Array(3 * 12 * no); // per observation: its reduced columns (<= 12) x 3
    const nf = new Float64Array(frames.length), nc = new Float64Array(params.length), nx = new Float64Array(points.length);
    for (;;) {
        // FinalizeIterationAndCheckIfMinimizerCanContinue, after iteration `iterations`.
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
        const ta = performance.now();
        // LM diagonal from the scaled Jacobian, kept after a rejected step.
        if (!reuseDiagonal) {
            colNorms(diagC, diagP);
            for (let i = 0; i < n; i++)
                diagC[i] = Math.min(p.maxDiagonal, Math.max(p.minDiagonal, diagC[i]));
            for (let i = 0; i < 3 * np; i++)
                diagP[i] = Math.min(p.maxDiagonal, Math.max(p.minDiagonal, diagP[i]));
        }
        reuseDiagonal = true;
        // Normal equations of the scaled, damped problem; points eliminated.
        S.fill(0);
        bC.fill(0);
        H.fill(0);
        bP.fill(0);
        for (let k = 0; k < no; k++) {
            if (!L.included[k])
                continue;
            columns(k, cols);
            const m = cols.idx.length, j = p.obsPoint[k], pv = !p.pointConstant[j];
            for (let a = 0; a < m; a++) {
                const ia = cols.idx[a], sa = scaleC[ia], a0 = cols.j0[a] * sa, a1 = cols.j1[a] * sa;
                bC[ia] += a0 * R[2 * k] + a1 * R[2 * k + 1];
                for (let b = 0; b < m; b++) {
                    const ib = cols.idx[b], sb = scaleC[ib];
                    S[ia * n + ib] += a0 * cols.j0[b] * sb + a1 * cols.j1[b] * sb;
                }
                if (pv)
                    for (let h = 0; h < 3; h++)
                        W[36 * k + 3 * a + h] = (a0 * JP[6 * k + h] + a1 * JP[6 * k + 3 + h]) * scaleP[3 * j + h];
            }
            if (pv) {
                for (let e = 0; e < 3; e++) {
                    const pe0 = JP[6 * k + e] * scaleP[3 * j + e], pe1 = JP[6 * k + 3 + e] * scaleP[3 * j + e];
                    bP[3 * j + e] += pe0 * R[2 * k] + pe1 * R[2 * k + 1];
                    for (let h = 0; h < 3; h++)
                        H[9 * j + 3 * e + h] += pe0 * JP[6 * k + h] * scaleP[3 * j + h] + pe1 * JP[6 * k + 3 + h] * scaleP[3 * j + h];
                }
            }
        }
        for (let i = 0; i < n; i++)
            S[i * n + i] += diagC[i] / radius;
        let ok = true;
        for (let j = 0; j < np && ok; j++) {
            if (p.pointConstant[j])
                continue;
            for (let e = 0; e < 3; e++)
                H[9 * j + 4 * e] += diagP[3 * j + e] / radius;
            if (!inverse3(H, 9 * j, Hinv, 9 * j)) {
                ok = false;
                break;
            }
            const t0p = L.pointStart[j], t1p = L.pointStart[j + 1];
            // E_a = W_a Hinv; S -= E_a W_b^T; b_C -= E_a b_P.
            const E = [], idx = [];
            for (let t = t0p; t < t1p; t++) {
                const k = L.pointObs[t];
                columns(k, cols);
                const m = cols.idx.length, Ek = new Float64Array(3 * m);
                for (let a = 0; a < m; a++)
                    for (let h = 0; h < 3; h++) {
                        let v = 0;
                        for (let g = 0; g < 3; g++)
                            v += W[36 * k + 3 * a + g] * Hinv[9 * j + 3 * g + h];
                        Ek[3 * a + h] = v;
                    }
                for (let a = 0; a < m; a++)
                    bC[cols.idx[a]] -= Ek[3 * a] * bP[3 * j] + Ek[3 * a + 1] * bP[3 * j + 1] + Ek[3 * a + 2] * bP[3 * j + 2];
                E.push(Ek);
                idx.push(cols.idx.slice());
            }
            for (let ta2 = 0; ta2 < E.length; ta2++) {
                const Ea = E[ta2], ia = idx[ta2];
                for (let tb = 0; tb < E.length; tb++) {
                    const kb = L.pointObs[t0p + tb], ib = idx[tb];
                    for (let a = 0; a < ia.length; a++)
                        for (let b = 0; b < ib.length; b++)
                            S[ia[a] * n + ib[b]] -= Ea[3 * a] * W[36 * kb + 3 * b] + Ea[3 * a + 1] * W[36 * kb + 3 * b + 1] + Ea[3 * a + 2] * W[36 * kb + 3 * b + 2];
                }
            }
        }
        const ts = performance.now();
        tAsm += ts - ta;
        let yC = new Float64Array(n);
        if (ok && n > 0) {
            ok = choleskyInPlace(S, n);
            if (ok)
                yC = choleskySolve(S, n, bC);
        }
        tSolve += performance.now() - ts;
        // Points: y_P = Hinv (b_P - sum W^T y_C). Step = -y (scaled), delta = step * scaling.
        const deltaC = new Float64Array(n), deltaP = new Float64Array(3 * np);
        let model = 0, finite = ok;
        if (ok) {
            const yP = new Float64Array(3 * np);
            for (let j = 0; j < np; j++) {
                if (p.pointConstant[j])
                    continue;
                const v = [bP[3 * j], bP[3 * j + 1], bP[3 * j + 2]];
                for (let t = L.pointStart[j]; t < L.pointStart[j + 1]; t++) {
                    const k = L.pointObs[t];
                    columns(k, cols);
                    for (let a = 0; a < cols.idx.length; a++)
                        for (let h = 0; h < 3; h++)
                            v[h] -= W[36 * k + 3 * a + h] * yC[cols.idx[a]];
                }
                for (let e = 0; e < 3; e++)
                    yP[3 * j + e] = Hinv[9 * j + 3 * e] * v[0] + Hinv[9 * j + 3 * e + 1] * v[1] + Hinv[9 * j + 3 * e + 2] * v[2];
            }
            for (let i = 0; i < n; i++)
                finite &&= Number.isFinite(yC[i]);
            for (let i = 0; i < 3 * np; i++)
                finite &&= Number.isFinite(yP[i]);
            if (finite) {
                // model_cost_change = -(J step)^T (r + J step / 2), J scaled, step = -y.
                for (let k = 0; k < no; k++) {
                    if (!L.included[k])
                        continue;
                    columns(k, cols);
                    let m0 = 0, m1 = 0;
                    cols.idx.forEach((i, t) => { m0 -= cols.j0[t] * scaleC[i] * yC[i]; m1 -= cols.j1[t] * scaleC[i] * yC[i]; });
                    const j = p.obsPoint[k];
                    if (!p.pointConstant[j])
                        for (let e = 0; e < 3; e++) {
                            m0 -= JP[6 * k + e] * scaleP[3 * j + e] * yP[3 * j + e];
                            m1 -= JP[6 * k + 3 + e] * scaleP[3 * j + e] * yP[3 * j + e];
                        }
                    model -= m0 * (R[2 * k] + m0 / 2) + m1 * (R[2 * k + 1] + m1 / 2);
                }
                for (let i = 0; i < n; i++)
                    deltaC[i] = -yC[i] * scaleC[i];
                for (let i = 0; i < 3 * np; i++)
                    deltaP[i] = -yP[i] * scaleP[i];
            }
        }
        if (!finite || !(model > 0)) {
            // HandleInvalidStep.
            if (++invalid >= p.maxInvalidSteps) {
                termination = Termination.Failure;
                message = "too many consecutive invalid steps";
                break;
            }
            radius /= decreaseFactor;
            decreaseFactor *= 2;
            reuseDiagonal = true;
            lastSuccessful = false;
            log?.(`bundle ${iterations}: invalid step (model ${model.toExponential(3)}), radius ${radius.toExponential(2)}`);
            continue;
        }
        invalid = 0;
        bundlePlus(p, L, frames, params, points, deltaC, deltaP, nf, nc, nx);
        const te = performance.now();
        const cand = bundleCost(p, L, nf, nc, nx).reduced;
        tEval += performance.now() - te;
        const candCost = Number.isFinite(cand) ? cand : Number.MAX_VALUE;
        if (oneSuccess) {
            const { xNorm, dNorm } = ambientNorms(p, L, frames, params, points, nf, nc, nx);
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
            frames = nf.slice();
            params = nc.slice();
            points = nx.slice();
            cost = evaluate();
            gMax = gradientNorm();
            successful++;
            oneSuccess = true;
            lastSuccessful = true;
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
        log?.(`bundle ${iterations}: cost ${(cost + fixedCost).toExponential(9)}, candidate ${(candCost + fixedCost).toExponential(9)}, ratio ${quality.toExponential(3)}, radius ${radius.toExponential(3)}, |g| ${gMax.toExponential(3)}`);
    }
    p.frames.set(frames);
    p.cameraParams.set(params);
    p.points.set(points);
    let residuals = 0;
    for (let k = 0; k < no; k++)
        residuals += 2 * L.included[k];
    return {
        termination, message, initialCost, finalCost: cost + fixedCost, iterations, successful, residuals,
        seconds: { total: (performance.now() - t0) / 1000, evaluate: tEval / 1000, assemble: tAsm / 1000, solve: tSolve / 1000 },
    };
}
/** Whether every frame and camera of the problem is held (COLMAP's points-only adjustments). */
export function bundlePointsOnly(p) {
    return bundleLayout(p).n === 0;
}
/**
 * solveBundleCpu for a problem whose frames and cameras are all held (n = 0), with the same
 * arithmetic in the same order and without the reduced camera system. Each point's 3 x 3 block is
 * damped, inverted and back-substituted on its own and only point Jacobians are evaluated. The work
 * runs point by point over the observations of each point (bundleLayout's pointObs, in observation
 * order), so a point is loaded once and its normal-equation sums stay in registers; the sums that
 * span all observations (cost, model) are formed per observation and then added up in observation
 * order, as solveBundleCpu adds them. Steps, costs and terminations are bit for bit those of
 * solveBundleCpu (and so Ceres').
 */
export function solvePointsCpu(p, log) {
    const t0 = performance.now();
    const L = bundleLayout(p);
    if (L.n !== 0)
        throw new Error("solvePointsCpu: the problem has variable frames or cameras");
    const no = p.obsPoint.length, np = p.pointConstant.length, nf = p.frameMode.length;
    let tEval = 0, tAsm = 0;
    let points = p.points.slice();
    const frames = p.frames, params = p.cameraParams, pointConstant = p.pointConstant;
    const loss = p.loss, lossScale = p.lossScale, trivial = loss === Loss.Trivial;
    const start = L.pointStart, order = L.pointObs, nt = start[np];
    // Rotation matrices of the frames as observe() forms them (quaternionMatrix), and whether
    // observe() takes the matrix (held frame) or the quaternion (rotate) for the camera point.
    const Mf = new Float64Array(9 * nf), M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    const useMatrix = new Uint8Array(nf);
    for (let f = 0; f < nf; f++) {
        quaternionMatrix(frames, 7 * f, M);
        for (let e = 0; e < 9; e++)
            Mf[9 * f + e] = M[e];
        useMatrix[f] = p.frameMode[f] === FrameMode.Constant ? 1 : 0;
    }
    // Per included observation, in point order (t): observe()'s inputs gathered once.
    const tF = new Int32Array(nt), tM = new Int32Array(nt), tC = new Int32Array(nt), tXY = new Float64Array(2 * nt);
    for (let t = 0; t < nt; t++) {
        const k = order[t], c = p.obsCamera[k];
        tF[t] = p.obsFrame[k];
        tM[t] = p.cameraModel[c];
        tC[t] = p.cameraOffset[c];
        tXY[2 * t] = p.obsXy[2 * k];
        tXY[2 * t + 1] = p.obsXy[2 * k + 1];
    }
    const R = new Float64Array(2 * nt), JP = new Float64Array(6 * nt);
    const termK = new Float64Array(no); // per observation (k): its cost, or its model term
    const rho = [0, 0, 0], Pc = [0, 0, 0];
    const rv = new Float64Array(2), jp = new Float64Array(6);
    // observe() for a held frame and camera at point (X0, X1, X2): the residual, and with `jac`
    // the point Jacobian, in observe()'s arithmetic. Writes rv[0..1] and jp[0..5].
    const project = (t, X0, X1, X2, jac) => {
        const f = tF[t], o = 7 * f, m = 9 * f;
        let P0, P1, P2;
        if (useMatrix[f]) {
            P0 = Mf[m] * X0 + Mf[m + 1] * X1 + Mf[m + 2] * X2 + frames[o + 4];
            P1 = Mf[m + 3] * X0 + Mf[m + 4] * X1 + Mf[m + 5] * X2 + frames[o + 5];
            P2 = Mf[m + 6] * X0 + Mf[m + 7] * X1 + Mf[m + 8] * X2 + frames[o + 6];
        }
        else {
            rotate(frames, o, X0, X1, X2, Pc);
            P0 = Pc[0] + frames[o + 4];
            P1 = Pc[1] + frames[o + 5];
            P2 = Pc[2] + frames[o + 6];
        }
        if (!(P2 >= EPS)) {
            rv[0] = 0;
            rv[1] = 0;
            if (jac) {
                jp[0] = 0;
                jp[1] = 0;
                jp[2] = 0;
                jp[3] = 0;
                jp[4] = 0;
                jp[5] = 0;
            }
            return;
        }
        const co = tC[t], model = tM[t];
        const iz = 1 / P2, u = P0 * iz, v = P1 * iz;
        const r2 = u * u + v * v;
        let fx, fy, cx, cy, g = 1, gu = 0, gv = 0;
        if (model === CameraModel.SimpleRadial) {
            fx = fy = params[co];
            cx = params[co + 1];
            cy = params[co + 2];
            const k1 = params[co + 3];
            g = 1 + k1 * r2;
            gu = 2 * k1 * u;
            gv = 2 * k1 * v;
            const du = u * (g - 1), dv = v * (g - 1);
            rv[0] = fx * (u + du) + cx - tXY[2 * t];
            rv[1] = fy * (v + dv) + cy - tXY[2 * t + 1];
        }
        else {
            if (model === CameraModel.Pinhole) {
                fx = params[co];
                fy = params[co + 1];
                cx = params[co + 2];
                cy = params[co + 3];
            }
            else {
                fx = fy = params[co];
                cx = params[co + 1];
                cy = params[co + 2];
            }
            if (model === CameraModel.Radial) {
                const k1 = params[co + 3], k2 = params[co + 4];
                g = 1 + k1 * r2 + k2 * r2 * r2;
                gu = 2 * u * (k1 + 2 * k2 * r2);
                gv = 2 * v * (k1 + 2 * k2 * r2);
                const du = u * (g - 1), dv = v * (g - 1);
                rv[0] = fx * (u + du) + cx - tXY[2 * t];
                rv[1] = fy * (v + dv) + cy - tXY[2 * t + 1];
            }
            else {
                rv[0] = (fx * P0) / P2 + cx - tXY[2 * t];
                rv[1] = (fy * P1) / P2 + cy - tXY[2 * t + 1];
            }
        }
        if (!jac)
            return;
        const a00 = fx * (g + u * gu), a01 = fx * u * gv, a10 = fy * v * gu, a11 = fy * (g + v * gv);
        const du0 = iz, du2 = -u * iz, dv1 = iz, dv2 = -v * iz;
        const A0 = a00 * du0, A1 = a01 * dv1, A2 = a00 * du2 + a01 * dv2, A3 = a10 * du0, A4 = a11 * dv1, A5 = a10 * du2 + a11 * dv2;
        jp[0] = A0 * Mf[m] + A1 * Mf[m + 3] + A2 * Mf[m + 6];
        jp[1] = A0 * Mf[m + 1] + A1 * Mf[m + 4] + A2 * Mf[m + 7];
        jp[2] = A0 * Mf[m + 2] + A1 * Mf[m + 5] + A2 * Mf[m + 8];
        jp[3] = A3 * Mf[m] + A4 * Mf[m + 3] + A5 * Mf[m + 6];
        jp[4] = A3 * Mf[m + 1] + A4 * Mf[m + 4] + A5 * Mf[m + 7];
        jp[5] = A3 * Mf[m + 2] + A4 * Mf[m + 5] + A5 * Mf[m + 8];
    };
    // Observations of held points are left out of the problem (bundleLayout's included); their
    // residuals see only held parameters, so their cost is the same at every state.
    let fixedCost = 0;
    {
        const r = [0, 0];
        for (let k = 0; k < no; k++) {
            if (L.included[k])
                continue;
            observe(p, k, frames, params, points, r);
            lossRho(loss, lossScale, r[0] * r[0] + r[1] * r[1], rho);
            fixedCost += 0.5 * rho[0];
        }
    }
    const scaleP = new Float64Array(3 * np).fill(1);
    // The state's sums: H and b of the scaled problem (undamped), the squared column norms of the
    // scaled Jacobian (the LM diagonal before clamping) and the tangent gradient.
    const H0 = new Float64Array(9 * np), bP = new Float64Array(3 * np), cN = new Float64Array(3 * np), gP = new Float64Array(3 * np);
    // The sums of point j from its residuals and Jacobians (stored at t), as solveBundleCpu forms
    // them: per observation in observation order, from zero.
    const pointSums = (j) => {
        const q = 3 * j, h9 = 9 * j, s0 = scaleP[q], s1 = scaleP[q + 1], s2 = scaleP[q + 2];
        let c0 = 0, c1 = 0, c2 = 0, g0 = 0, g1 = 0, g2 = 0, b0 = 0, b1 = 0, b2 = 0;
        let h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, h5 = 0, h6 = 0, h7 = 0, h8 = 0;
        for (let t = start[j], e = start[j + 1]; t < e; t++) {
            const a = 6 * t, R0 = R[2 * t], R1 = R[2 * t + 1];
            const J0 = JP[a], J1 = JP[a + 1], J2 = JP[a + 2], J3 = JP[a + 3], J4 = JP[a + 4], J5 = JP[a + 5];
            c0 += (J0 * J0 + J3 * J3) * (s0 * s0);
            c1 += (J1 * J1 + J4 * J4) * (s1 * s1);
            c2 += (J2 * J2 + J5 * J5) * (s2 * s2);
            g0 -= J0 * R0 + J3 * R1;
            g1 -= J1 * R0 + J4 * R1;
            g2 -= J2 * R0 + J5 * R1;
            const p00 = J0 * s0, p10 = J3 * s0, p01 = J1 * s1, p11 = J4 * s1, p02 = J2 * s2, p12 = J5 * s2;
            b0 += p00 * R0 + p10 * R1;
            h0 += p00 * J0 * s0 + p10 * J3 * s0;
            h1 += p00 * J1 * s1 + p10 * J4 * s1;
            h2 += p00 * J2 * s2 + p10 * J5 * s2;
            b1 += p01 * R0 + p11 * R1;
            h3 += p01 * J0 * s0 + p11 * J3 * s0;
            h4 += p01 * J1 * s1 + p11 * J4 * s1;
            h5 += p01 * J2 * s2 + p11 * J5 * s2;
            b2 += p02 * R0 + p12 * R1;
            h6 += p02 * J0 * s0 + p12 * J3 * s0;
            h7 += p02 * J1 * s1 + p12 * J4 * s1;
            h8 += p02 * J2 * s2 + p12 * J5 * s2;
        }
        cN[q] = c0;
        cN[q + 1] = c1;
        cN[q + 2] = c2;
        gP[q] = g0;
        gP[q + 1] = g1;
        gP[q + 2] = g2;
        bP[q] = b0;
        bP[q + 1] = b1;
        bP[q + 2] = b2;
        H0[h9] = h0;
        H0[h9 + 1] = h1;
        H0[h9 + 2] = h2;
        H0[h9 + 3] = h3;
        H0[h9 + 4] = h4;
        H0[h9 + 5] = h5;
        H0[h9 + 6] = h6;
        H0[h9 + 7] = h7;
        H0[h9 + 8] = h8;
    };
    // Residuals and Jacobians at `points`, and with `withSums` the sums; returns the cost.
    const evaluate = (withSums) => {
        const te = performance.now();
        for (let j = 0; j < np; j++) {
            const e = start[j + 1];
            let t = start[j];
            if (t === e)
                continue;
            const X0 = points[3 * j], X1 = points[3 * j + 1], X2 = points[3 * j + 2];
            for (; t < e; t++) {
                project(t, X0, X1, X2, true);
                const r0 = rv[0], r1 = rv[1], sq = r0 * r0 + r1 * r1;
                if (trivial) {
                    rho[0] = sq;
                    rho[1] = 1;
                }
                else
                    lossRho(loss, lossScale, sq, rho);
                termK[order[t]] = 0.5 * rho[0];
                const sr = Math.sqrt(rho[1]), a = 6 * t;
                R[2 * t] = sr * r0;
                R[2 * t + 1] = sr * r1;
                JP[a] = sr * jp[0];
                JP[a + 1] = sr * jp[1];
                JP[a + 2] = sr * jp[2];
                JP[a + 3] = sr * jp[3];
                JP[a + 4] = sr * jp[4];
                JP[a + 5] = sr * jp[5];
            }
            if (withSums)
                pointSums(j);
        }
        let cost = 0;
        for (let k = 0; k < no; k++)
            if (L.included[k])
                cost += termK[k];
        tEval += performance.now() - te;
        return cost;
    };
    const sums = () => {
        const ta = performance.now();
        for (let j = 0; j < np; j++)
            if (start[j] !== start[j + 1])
                pointSums(j);
        tAsm += performance.now() - ta;
    };
    const candidateCost = (X) => {
        const te = performance.now();
        for (let j = 0; j < np; j++) {
            const e = start[j + 1];
            let t = start[j];
            if (t === e)
                continue;
            const X0 = X[3 * j], X1 = X[3 * j + 1], X2 = X[3 * j + 2];
            for (; t < e; t++) {
                project(t, X0, X1, X2, false);
                const sq = rv[0] * rv[0] + rv[1] * rv[1];
                if (trivial)
                    termK[order[t]] = 0.5 * sq;
                else {
                    lossRho(loss, lossScale, sq, rho);
                    termK[order[t]] = 0.5 * rho[0];
                }
            }
        }
        let reduced = 0;
        for (let k = 0; k < no; k++)
            if (L.included[k])
                reduced += termK[k];
        tEval += performance.now() - te;
        return reduced;
    };
    const gradientMax = () => {
        let dmax = 0;
        for (let j = 0; j < np; j++) {
            if (pointConstant[j])
                continue;
            for (let e = 0; e < 3; e++) {
                const a = points[3 * j + e];
                dmax = Math.max(dmax, Math.abs(a - (a + gP[3 * j + e])));
            }
        }
        return dmax;
    };
    let cost = evaluate(!p.jacobiScaling);
    const initialCost = cost + fixedCost;
    if (p.jacobiScaling) {
        // Squared column norms of the unscaled Jacobian (the scaling still one), then the scaling.
        sums();
        for (let i = 0; i < 3 * np; i++)
            scaleP[i] = 1 / (1 + Math.sqrt(cN[i]));
        sums();
    }
    let radius = p.initialRadius, decreaseFactor = 2, reuseDiagonal = false;
    const diagP = new Float64Array(3 * np);
    let iterations = 0, successful = 1, invalid = 0, oneSuccess = false;
    let termination = Termination.NoConvergence, message = "maximum iterations";
    let lastSuccessful = true;
    let gMax = gradientMax();
    const Hinv = new Float64Array(9 * np), yP = new Float64Array(3 * np), nx = new Float64Array(points.length);
    for (;;) {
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
        const ta = performance.now();
        if (!reuseDiagonal)
            for (let i = 0; i < 3 * np; i++)
                diagP[i] = Math.min(p.maxDiagonal, Math.max(p.minDiagonal, cN[i]));
        reuseDiagonal = true;
        let ok = true;
        for (let j = 0; j < np; j++) {
            if (pointConstant[j])
                continue;
            // inverse3 of the damped block, its arithmetic inline.
            const h = 9 * j;
            const a00 = H0[h] + diagP[3 * j] / radius, a01 = H0[h + 1], a02 = H0[h + 2];
            const a11 = H0[h + 4] + diagP[3 * j + 1] / radius, a12 = H0[h + 5], a22 = H0[h + 8] + diagP[3 * j + 2] / radius;
            const c00 = a11 * a22 - a12 * a12, c01 = a02 * a12 - a01 * a22, c02 = a01 * a12 - a02 * a11;
            const det = a00 * c00 + a01 * c01 + a02 * c02;
            if (!(Math.abs(det) > 0) || !Number.isFinite(det)) {
                ok = false;
                break;
            }
            const i11 = a00 * a22 - a02 * a02, i12 = a01 * a02 - a00 * a12, i22 = a00 * a11 - a01 * a01;
            Hinv[h] = c00 / det;
            Hinv[h + 1] = c01 / det;
            Hinv[h + 2] = c02 / det;
            Hinv[h + 3] = c01 / det;
            Hinv[h + 4] = i11 / det;
            Hinv[h + 5] = i12 / det;
            Hinv[h + 6] = c02 / det;
            Hinv[h + 7] = i12 / det;
            Hinv[h + 8] = i22 / det;
        }
        tAsm += performance.now() - ta;
        let model = 0, finite = ok;
        if (ok) {
            for (let j = 0; j < np; j++) {
                if (pointConstant[j]) {
                    yP[3 * j] = 0;
                    yP[3 * j + 1] = 0;
                    yP[3 * j + 2] = 0;
                    continue;
                }
                const v0 = bP[3 * j], v1 = bP[3 * j + 1], v2 = bP[3 * j + 2], h = 9 * j;
                yP[3 * j] = Hinv[h] * v0 + Hinv[h + 1] * v1 + Hinv[h + 2] * v2;
                yP[3 * j + 1] = Hinv[h + 3] * v0 + Hinv[h + 4] * v1 + Hinv[h + 5] * v2;
                yP[3 * j + 2] = Hinv[h + 6] * v0 + Hinv[h + 7] * v1 + Hinv[h + 8] * v2;
            }
            for (let i = 0; i < 3 * np; i++)
                finite &&= Number.isFinite(yP[i]);
            if (finite) {
                for (let j = 0; j < np; j++) {
                    const e = start[j + 1];
                    let t = start[j];
                    if (t === e)
                        continue;
                    const q = 3 * j, s0 = scaleP[q], s1 = scaleP[q + 1], s2 = scaleP[q + 2], z0 = yP[q], z1 = yP[q + 1], z2 = yP[q + 2];
                    for (; t < e; t++) {
                        const a = 6 * t;
                        let m0 = 0, m1 = 0;
                        m0 -= JP[a] * s0 * z0;
                        m1 -= JP[a + 3] * s0 * z0;
                        m0 -= JP[a + 1] * s1 * z1;
                        m1 -= JP[a + 4] * s1 * z1;
                        m0 -= JP[a + 2] * s2 * z2;
                        m1 -= JP[a + 5] * s2 * z2;
                        termK[order[t]] = m0 * (R[2 * t] + m0 / 2) + m1 * (R[2 * t + 1] + m1 / 2);
                    }
                }
                for (let k = 0; k < no; k++)
                    if (L.included[k])
                        model -= termK[k];
            }
        }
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
            log?.(`points ${iterations}: invalid step (model ${model.toExponential(3)}), radius ${radius.toExponential(2)}`);
            continue;
        }
        invalid = 0;
        nx.set(points);
        for (let j = 0; j < np; j++) {
            if (pointConstant[j])
                continue;
            for (let e = 0; e < 3; e++)
                nx[3 * j + e] = points[3 * j + e] + -yP[3 * j + e] * scaleP[3 * j + e];
        }
        const cand = candidateCost(nx);
        const candCost = Number.isFinite(cand) ? cand : Number.MAX_VALUE;
        if (oneSuccess) {
            let xx = 0, dd = 0;
            for (let j = 0; j < np; j++) {
                if (pointConstant[j])
                    continue;
                for (let e = 0; e < 3; e++) {
                    const a = points[3 * j + e], d = a - nx[3 * j + e];
                    xx += a * a;
                    dd += d * d;
                }
            }
            if (Math.sqrt(dd) <= p.parameterTolerance * (Math.sqrt(xx) + p.parameterTolerance)) {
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
            points.set(nx);
            cost = evaluate(true);
            gMax = gradientMax();
            successful++;
            oneSuccess = true;
            lastSuccessful = true;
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
        log?.(`points ${iterations}: cost ${(cost + fixedCost).toExponential(9)}, candidate ${(candCost + fixedCost).toExponential(9)}, ratio ${quality.toExponential(3)}, radius ${radius.toExponential(3)}, |g| ${gMax.toExponential(3)}`);
    }
    p.points.set(points);
    let residuals = 0;
    for (let k = 0; k < no; k++)
        residuals += 2 * L.included[k];
    return {
        termination, message, initialCost, finalCost: cost + fixedCost, iterations, successful, residuals,
        seconds: { total: (performance.now() - t0) / 1000, evaluate: tEval / 1000, assemble: tAsm / 1000, solve: 0 },
    };
}
//# sourceMappingURL=bundle-adjustment.js.map