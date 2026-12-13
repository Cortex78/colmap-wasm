/**
 * Entry (r, c) of the matrix both solvers factorise, exactly, as a double-double (hi, lo):
 * (S[r][c] + S[c][r]) / 2, plus a * f32(w_i w_j) on entries of the same axis.
 */
export declare function centreEntry(S: Float32Array, n: number, w: Float32Array, a: number, r: number, c: number, out: Float64Array, t: Float64Array): void;
/** The same matrix's lower triangle in f64 (each entry rounded once), as the CPU path factorises it. */
export declare function centreMatrixF64(S: Float32Array, n: number, w: Float32Array, a: number, A: Float64Array): void;
/** In-place Cholesky of the lower triangle; false if a pivot is not positive. */
export declare function choleskyLower(a: Float64Array, n: number): boolean;
export declare function solveLower(l: Float64Array, n: number, b: ArrayLike<number>, x: Float64Array): void;
/**
 * Refines x0 (the f64 solution with factor L) against the exact matrix with double-double residuals;
 * returns the reference as (hi, lo) and the number of refinement steps.
 */
export declare function refineReference(S: Float32Array, n: number, w: Float32Array, a: number, g: ArrayLike<number>, L: Float64Array, x0: Float64Array): {
    hi: Float64Array<ArrayBuffer>;
    lo: Float64Array<ArrayBuffer>;
    steps: number;
};
/**
 * Errors of x against the reference (hi, lo), relative to the reference's largest entry: all of it,
 * and with the three translation directions (w on one axis) removed from both.
 */
export declare function centreErrors(x: ArrayLike<number>, ref: {
    hi: Float64Array;
    lo: Float64Array;
}, w: Float32Array): {
    all: number;
    translationFree: number;
};
