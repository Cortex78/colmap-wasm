// Web Worker on the colmap64-jspi build of COLMAP (JavaScript Promise Integration and wasm
// exceptions, Chrome 137+): global positioning can run outside Ceres (src/positioning.ts).
import createModule from "../wasm/colmap64-jspi.mjs";
import { solveInWorker, warmPositioningGpu } from "./positioning-worker.js";
import { serve } from "./worker-core.js";
import { solveBundleInWorker, warmBundleGpu } from "./bundle-worker.js";
import { solvePairsInWorker, warmPairPool } from "./pair-pool.js";
serve(createModule, solveInWorker, warmPositioningGpu, { solve: solvePairsInWorker, warm: warmPairPool }, { solve: solveBundleInWorker, warm: warmBundleGpu });
//# sourceMappingURL=worker64-jspi.js.map