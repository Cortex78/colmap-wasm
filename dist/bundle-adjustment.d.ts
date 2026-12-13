/** Heap views of a COLMAP module. */
export interface BundleHeap {
    HEAPF64: Float64Array;
    HEAPU32: Uint32Array;
    HEAP32: Int32Array;
    HEAPU8: Uint8Array;
}
export declare const CameraModel: {
    readonly SimplePinhole: 0;
    readonly Pinhole: 1;
    readonly SimpleRadial: 2;
    readonly Radial: 3;
};
export declare const Loss: {
    readonly Trivial: 0;
    readonly SoftL1: 1;
    readonly Cauchy: 2;
    readonly Huber: 3;
};
export type Loss = (typeof Loss)[keyof typeof Loss];
export declare const FrameMode: {
    readonly Variable: 0;
    readonly Constant: 1;
    readonly ConstantRotation: 2;
};
export declare const Termination: {
    readonly Convergence: 0;
    readonly NoConvergence: 1;
    readonly Failure: 2;
};
export type Termination = (typeof Termination)[keyof typeof Termination];
export interface BundleProblem {
    frames: Float64Array;
    frameMode: Int32Array;
    frameFixed: Int32Array;
    cameraModel: Int32Array;
    cameraOffset: Int32Array;
    cameraParams: Float64Array;
    cameraVariable: Uint8Array;
    points: Float64Array;
    pointConstant: Uint8Array;
    obsFrame: Uint32Array;
    obsCamera: Uint32Array;
    obsPoint: Uint32Array;
    obsXy: Float64Array;
    loss: Loss;
    lossScale: number;
    maxIterations: number;
    functionTolerance: number;
    gradientTolerance: number;
    parameterTolerance: number;
    maxInvalidSteps: number;
    initialRadius: number;
    maxRadius: number;
    minRadius: number;
    minRelativeDecrease: number;
    minDiagonal: number;
    maxDiagonal: number;
    jacobiScaling: boolean;
}
export declare const BUNDLE_DESCRIPTOR = 36;
/** Copies the problem out of the module's memory (descriptor layout: native/entry/web.cc). */
export declare function readBundleProblem(m: BundleHeap, descriptor: number): BundleProblem;
export interface BundleSummary {
    termination: Termination;
    message: string;
    /** Ceres' costs: the reduced problem's plus the residuals whose blocks are all constant. */
    initialCost: number;
    finalCost: number;
    /** Iterations after iteration zero, valid or not. */
    iterations: number;
    successful: number;
    /** Residuals of blocks with a variable parameter (Ceres' num_residuals_reduced). */
    residuals: number;
    seconds: {
        total: number;
        evaluate: number;
        assemble: number;
        solve: number;
    };
    gpu?: boolean;
}
/** Writes the solution and the summary for COLMAP to continue with. */
export declare function writeBundleSolution(m: BundleHeap, descriptor: number, p: BundleProblem, s: BundleSummary): void;
/** Ceres' robust losses: rho(s), rho'(s), rho''(s) at s = |r|^2. */
export declare function lossRho(loss: Loss, a: number, s: number, out: number[]): void;
/** Rotation matrix of a quaternion (x, y, z, w) as Eigen's toRotationMatrix computes it. */
export declare function quaternionMatrix(q: ArrayLike<number>, o: number, M: number[]): void;
/** Ceres' EigenQuaternionManifold::Plus: q_delta(delta) * q, left multiplication, no normalisation. */
export declare function quaternionPlus(q: ArrayLike<number>, o: number, d0: number, d1: number, d2: number, out: Float64Array, oo: number): void;
/**
 * The parameterisation Ceres works in: the tangent columns of each variable block, in the
 * reduced camera system (frames, then cameras) or per point.
 */
export interface BundleLayout {
    /** Per frame: its columns' offset in the reduced system, and which of the six tangent components (rotation 0-2, translation 3-5) they are. */
    frameOffset: Int32Array;
    frameCols: number[][];
    /** Per camera: offset in the reduced system and the indices of its variable parameters. */
    cameraOffset: Int32Array;
    cameraCols: number[][];
    /** Reduced system size. */
    n: number;
    /** Whether each observation's residual block has a variable parameter block. */
    included: Uint8Array;
    /** Variable points, and per point its included observations. */
    pointStart: Uint32Array;
    pointObs: Uint32Array;
}
export declare function bundleLayout(p: BundleProblem): BundleLayout;
/**
 * One observation's residual (2) and, with `jac`, the Jacobians of the raw residual with respect
 * to the point (2x3, row-major), the frame's six tangent components (2x6) and the camera's
 * parameters (2 x number of parameters). Returns false if the point has no projectable depth
 * (residual and Jacobians zero, as in COLMAP's cost functors).
 */
export declare function observe(p: BundleProblem, k: number, frames: Float64Array, params: Float64Array, points: Float64Array, r: number[], jac?: {
    P: number[];
    F: number[];
    C: number[];
}): boolean;
/** Ceres' cost of the problem at a state: the reduced problem's, and the constant residuals'. */
export declare function bundleCost(p: BundleProblem, L: BundleLayout, frames?: Float64Array<ArrayBufferLike>, params?: Float64Array<ArrayBufferLike>, points?: Float64Array<ArrayBufferLike>): {
    reduced: number;
    fixed: number;
};
/** Ceres' Plus on every variable block: x + delta (tangent, by layout) into the out arrays. */
export declare function bundlePlus(p: BundleProblem, L: BundleLayout, frames: Float64Array, params: Float64Array, points: Float64Array, deltaC: Float64Array, deltaP: Float64Array, outF: Float64Array, outC: Float64Array, outP: Float64Array): void;
/**
 * Ambient-space norms over the variable blocks (Ceres' reduced parameter vector): of x, and of
 * x - y for another state y (the step, or Plus(x, -gradient)); max and Euclidean.
 */
export declare function ambientNorms(p: BundleProblem, L: BundleLayout, f1: Float64Array, c1: Float64Array, x1: Float64Array, f2: Float64Array, c2: Float64Array, x2: Float64Array): {
    xNorm: number;
    dNorm: number;
    dMax: number;
};
/** Dense Cholesky (lower, in place, row-major n x n); false if not positive definite. */
export declare function choleskyInPlace(S: Float64Array, n: number): boolean;
export declare function choleskySolve(L: Float64Array, n: number, b: Float64Array): Float64Array;
/**
 * Levenberg-Marquardt as Ceres 2.2's trust-region minimiser runs it (Jacobi scaling from
 * iteration zero, the LM diagonal clamped and refreshed after each successful step, step
 * validity from the model, Ceres' tests in its order), each step solved exactly by eliminating
 * the points and factorising the reduced camera system. Writes the solution into `p`.
 */
export declare function solveBundleCpu(p: BundleProblem, log?: (s: string) => void): BundleSummary;
/** Whether every frame and camera of the problem is held (COLMAP's points-only adjustments). */
export declare function bundlePointsOnly(p: BundleProblem): boolean;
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
export declare function solvePointsCpu(p: BundleProblem, log?: (s: string) => void): BundleSummary;
