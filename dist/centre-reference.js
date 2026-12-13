// A reference solution of the centre system for checks: the double-precision Cholesky factor,
// refined with residuals in double-double arithmetic (about 106 bits), so that it converges to
// the exact solution of the matrix as formed from S (f32) and the penalty, while cond * 2^-53 < 1.
const SPLIT = 134217729; // 2^27 + 1
function twoSum(a, b, out) { const s = a + b, v = s - a; out[0] = s; out[1] = (a - (s - v)) + (b - v); }
function twoProd(a, b, out) {
    const p = a * b;
    let t = SPLIT * a;
    const ah = t - (t - a), al = a - ah;
    t = SPLIT * b;
    const bh = t - (t - b), bl = b - bh;
    out[0] = p;
    out[1] = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}
/**
 * Entry (r, c) of the matrix both solvers factorise, exactly, as a double-double (hi, lo):
 * (S[r][c] + S[c][r]) / 2, plus a * f32(w_i w_j) on entries of the same axis.
 */
export function centreEntry(S, n, w, a, r, c, out, t) {
    twoSum(S[r * n + c], S[c * n + r], out);
    out[0] *= 0.5;
    out[1] *= 0.5;
    if (r % 3 === c % 3 && a !== 0) {
        const p = a * Math.fround(w[(r / 3) | 0] * w[(c / 3) | 0]); // exact: two f32
        twoSum(out[0], p, t);
        const lo = t[1] + out[1];
        out[0] = t[0] + lo;
        out[1] = lo - (out[0] - t[0]);
    }
}
/** The same matrix's lower triangle in f64 (each entry rounded once), as the CPU path factorises it. */
export function centreMatrixF64(S, n, w, a, A) {
    const e = new Float64Array(2), t = new Float64Array(2);
    for (let r = 0; r < n; r++)
        for (let c = 0; c <= r; c++) {
            centreEntry(S, n, w, a, r, c, e, t);
            A[r * n + c] = e[0] + e[1];
        }
}
/** In-place Cholesky of the lower triangle; false if a pivot is not positive. */
export function choleskyLower(a, n) {
    for (let col = 0; col < n; col++) {
        const cc = col * n;
        let d = a[cc + col];
        for (let h = 0; h < col; h++)
            d -= a[cc + h] * a[cc + h];
        if (!(d > 0))
            return false;
        const l = Math.sqrt(d);
        a[cc + col] = l;
        for (let row = col + 1; row < n; row++) {
            const rr = row * n;
            let v = a[rr + col];
            for (let h = 0; h < col; h++)
                v -= a[rr + h] * a[cc + h];
            a[rr + col] = v / l;
        }
    }
    return true;
}
export function solveLower(l, n, b, x) {
    for (let r = 0; r < n; r++) {
        let v = b[r];
        for (let h = 0; h < r; h++)
            v -= l[r * n + h] * x[h];
        x[r] = v / l[r * n + r];
    }
    for (let r = n - 1; r >= 0; r--) {
        let v = x[r];
        for (let h = r + 1; h < n; h++)
            v -= l[h * n + r] * x[h];
        x[r] = v / l[r * n + r];
    }
}
/**
 * Refines x0 (the f64 solution with factor L) against the exact matrix with double-double residuals;
 * returns the reference as (hi, lo) and the number of refinement steps.
 */
export function refineReference(S, n, w, a, g, L, x0) {
    const hi = Float64Array.from(x0), lo = new Float64Array(n), r = new Float64Array(n), d = new Float64Array(n);
    const e = new Float64Array(2), t = new Float64Array(2), p = new Float64Array(2), q = new Float64Array(2);
    let steps = 0;
    for (; steps < 8; steps++) {
        for (let i = 0; i < n; i++) {
            // acc = g_i - sum_j A_ij x_j, in double-double.
            let ah = g[i], al = 0;
            for (let j = 0; j < n; j++) {
                centreEntry(S, n, w, a, i, j, e, t);
                twoProd(e[0], hi[j], p);
                p[1] += e[0] * lo[j] + e[1] * hi[j];
                twoSum(ah, -p[0], q);
                const l2 = q[1] + al - p[1];
                ah = q[0] + l2;
                al = l2 - (ah - q[0]);
            }
            r[i] = ah + al;
        }
        solveLower(L, n, r, d);
        let dm = 0, xm = 0;
        for (let i = 0; i < n; i++) {
            twoSum(hi[i], d[i], q);
            const l2 = q[1] + lo[i];
            hi[i] = q[0] + l2;
            lo[i] = l2 - (hi[i] - q[0]);
            dm = Math.max(dm, Math.abs(d[i]));
            xm = Math.max(xm, Math.abs(hi[i]));
        }
        if (dm <= 1e-24 * xm) {
            steps++;
            break;
        }
    }
    return { hi, lo, steps };
}
/**
 * Errors of x against the reference (hi, lo), relative to the reference's largest entry: all of it,
 * and with the three translation directions (w on one axis) removed from both.
 */
export function centreErrors(x, ref, w) {
    const n = ref.hi.length, nc = n / 3;
    const err = new Float64Array(n), refv = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        err[i] = (x[i] - ref.hi[i]) - ref.lo[i];
        refv[i] = ref.hi[i] + ref.lo[i];
    }
    const maxAbs = (v) => v.reduce((m, u) => Math.max(m, Math.abs(u)), 0);
    const all = maxAbs(err) / maxAbs(refv);
    let w2 = 0;
    for (let k = 0; k < nc; k++)
        w2 += w[k] * w[k];
    for (const v of [err, refv])
        for (let ax = 0; ax < 3; ax++) {
            let dot = 0;
            for (let k = 0; k < nc; k++)
                dot += w[k] * v[3 * k + ax];
            for (let k = 0; k < nc; k++)
                v[3 * k + ax] -= (dot / w2) * w[k];
        }
    return { all, translationFree: maxAbs(err) / maxAbs(refv) };
}
//# sourceMappingURL=centre-reference.js.map