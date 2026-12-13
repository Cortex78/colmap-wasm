export declare const DF = "\n// Product form: 0 = fma (exact if fused), 1 = Dekker splitting (exact if not contracted).\noverride PROD: u32 = 0u;\n\nfn twoSum(a: f32, b: f32) -> vec2<f32> { let s = a + b; let v = s - a; return vec2<f32>(s, (a - (s - v)) + (b - v)); }\nfn quickTwoSum(a: f32, b: f32) -> vec2<f32> { let s = a + b; return vec2<f32>(s, b - (s - a)); }\nfn split(a: f32) -> vec2<f32> { let t = 4097.0 * a; let hi = t - (t - a); return vec2<f32>(hi, a - hi); }\nfn twoProd(a: f32, b: f32) -> vec2<f32> {\n  let p = a * b;\n  if (PROD == 0u) { return vec2<f32>(p, fma(a, b, -p)); }\n  let x = split(a); let y = split(b);\n  return vec2<f32>(p, ((x.x * y.x - p) + x.x * y.y + x.y * y.x) + x.y * y.y);\n}\nfn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {\n  let s = twoSum(a.x, b.x); let t = twoSum(a.y, b.y);\n  let u = quickTwoSum(s.x, s.y + t.x);\n  return quickTwoSum(u.x, u.y + t.y);\n}\nfn dfNeg(a: vec2<f32>) -> vec2<f32> { return -a; }\nfn dfMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let p = twoProd(a.x, b.x); return quickTwoSum(p.x, p.y + (a.x * b.y + a.y * b.x)); }\nfn dfDiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {\n  let q1 = a.x / b.x;\n  let r = dfAdd(a, dfNeg(dfMul(vec2<f32>(q1, 0.0), b)));\n  let q2 = r.x / b.x;\n  let r2 = dfAdd(r, dfNeg(dfMul(vec2<f32>(q2, 0.0), b)));\n  let q3 = r2.x / b.x;\n  return dfAdd(quickTwoSum(q1, q2), vec2<f32>(q3, 0.0));\n}\nfn dfSqrt(a: vec2<f32>) -> vec2<f32> {\n  if (a.x <= 0.0) { return vec2<f32>(0.0, 0.0); }\n  let x = sqrt(a.x);\n  let r = dfAdd(a, dfNeg(twoProd(x, x)));\n  return quickTwoSum(x, r.x / (2.0 * x));\n}\n";
export declare const QF = "\nfn qs(a: f32, b: f32) -> vec2<f32> { let s = a + b; return vec2<f32>(s, b - (s - a)); }\nfn qfRenorm(c0i: f32, c1i: f32, c2i: f32, c3i: f32, c4i: f32) -> vec4<f32> {\n  var c0 = c0i; var c1 = c1i; var c2 = c2i; var c3 = c3i; var c4 = c4i;\n  var t = qs(c3, c4); var s0 = t.x; c4 = t.y;\n  t = qs(c2, s0); s0 = t.x; c3 = t.y;\n  t = qs(c1, s0); s0 = t.x; c2 = t.y;\n  t = qs(c0, s0); c0 = t.x; c1 = t.y;\n  s0 = c0; var s1 = c1; var s2 = 0.0; var s3 = 0.0;\n  if (s1 != 0.0) {\n    t = qs(s1, c2); s1 = t.x; s2 = t.y;\n    if (s2 != 0.0) { t = qs(s2, c3); s2 = t.x; s3 = t.y; if (s3 != 0.0) { s3 += c4; } else { s2 += c4; } }\n    else { t = qs(s1, c3); s1 = t.x; s2 = t.y; if (s2 != 0.0) { t = qs(s2, c4); s2 = t.x; s3 = t.y; } else { t = qs(s1, c4); s1 = t.x; s2 = t.y; } }\n  } else {\n    t = qs(s0, c2); s0 = t.x; s1 = t.y;\n    if (s1 != 0.0) { t = qs(s1, c3); s1 = t.x; s2 = t.y; if (s2 != 0.0) { t = qs(s2, c4); s2 = t.x; s3 = t.y; } else { t = qs(s1, c4); s1 = t.x; s2 = t.y; } }\n    else { t = qs(s0, c3); s0 = t.x; s1 = t.y; if (s1 != 0.0) { t = qs(s1, c4); s1 = t.x; s2 = t.y; } else { t = qs(s0, c4); s0 = t.x; s1 = t.y; } }\n  }\n  return vec4<f32>(s0, s1, s2, s3);\n}\nfn qfAddF(a: vec4<f32>, b: f32) -> vec4<f32> {\n  let t0 = twoSum(a.x, b); let t1 = twoSum(a.y, t0.y); let t2 = twoSum(a.z, t1.y); let t3 = twoSum(a.w, t2.y);\n  return qfRenorm(t0.x, t1.x, t2.x, t3.x, t3.y);\n}\nfn qfAddProd(a: vec4<f32>, x: f32, y: f32) -> vec4<f32> { let p = twoProd(x, y); return qfAddF(qfAddF(a, p.x), p.y); }\n";
/**
 * Whether two-sum and two-product are exact on this device, for each product form
 * (0: fma, 1: Dekker splitting). Exact means hi + lo equals the double-precision sum or product.
 */
export declare function checkFloatPairs(device: GPUDevice): Promise<{
    sum: boolean;
    prod: [boolean, boolean];
}>;
/**
 * The translation directions in scaled variables, w_i = f32(1 / sigma_i) per centre and axis, and
 * f32(1 / |w|^2) (per axis); the GPU and the CPU paths both form the penalty from these values.
 */
export declare function translationWeights(sigma: ArrayLike<number>): {
    w: Float32Array<ArrayBuffer>;
    invW2: number;
};
/** The penalty factor a = f32(mu * invW2), as the GPU forms it from f32 mu; entry (i, j) of an axis is a * f32(w_i w_j). */
export declare const centrePenalty: (mu: number, invW2: number) => number;
export interface CentreSolver {
    /** Factorises the symmetric part of S plus the translation penalty and solves for the right-hand side. */
    encode(enc: GPUCommandEncoder, penalty: number, stages?: {
        factor?: boolean;
        solve?: boolean;
    }): void;
    /** Solution, double-float pairs (hi, lo) per unknown. */
    y: GPUBuffer;
    /** [0] > 0 if a pivot was not positive (the factorisation failed), [1] the penalty applied. */
    info: GPUBuffer;
    destroy(): void;
}
type Pipelines = {
    bgl: GPUBindGroupLayout;
    bgl2: GPUBindGroupLayout;
    pl: Record<"prepare" | "load" | "potrf" | "trsm" | "syrk" | "solve" | "finish" | "residual" | "correct", GPUComputePipeline>;
};
/**
 * Checks the device's float pairs and compiles the solver's pipelines (in parallel), once per device
 * and right-hand-side layout; later calls share the result. Call it ahead of time to take the
 * compilation off the solve.
 */
export declare function prepareCentreSolver(device: GPUDevice, layout: {
    stride: number;
    offset: number;
}): Promise<Pipelines>;
export declare function createCentreSolver(device: GPUDevice, n: number, S: GPUBuffer, rhs: GPUBuffer, sigma: Float32Array, layout: {
    stride: number;
    offset: number;
}, out?: {
    yc: GPUBuffer;
    step: GPUBuffer;
}, refine?: number): Promise<CentreSolver>;
export {};
