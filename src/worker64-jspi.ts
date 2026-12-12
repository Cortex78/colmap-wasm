// Web Worker on the colmap64-jspi build of COLMAP (JavaScript Promise Integration and wasm
// exceptions, Chrome 137+): global positioning can run outside Ceres (src/positioning.ts).
import createModule from "../wasm/colmap64-jspi.mjs";
import { solveInWorker, warmPositioningGpu } from "./positioning-worker.ts";
import { serve } from "./worker-core.ts";
import { solveBundleInWorker, warmBundleGpu } from "./bundle-worker.ts";
import { solvePairsInWorker, warmPairPool } from "./pair-pool.ts";

serve(createModule, solveInWorker, warmPositioningGpu, { solve: solvePairsInWorker, warm: warmPairPool }, { solve: solveBundleInWorker, warm: warmBundleGpu });
