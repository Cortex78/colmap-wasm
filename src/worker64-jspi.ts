// Web Worker on the colmap64-jspi build of COLMAP (JavaScript Promise Integration and wasm
// exceptions, Chrome 137+): global positioning can run outside Ceres (src/positioning.ts).
import createModule from "../wasm/colmap64-jspi.mjs";
import { solveInWorker, warmPositioningGpu } from "./positioning-worker.ts";
import { serve } from "./worker-core.ts";

serve(createModule, solveInWorker, warmPositioningGpu);
