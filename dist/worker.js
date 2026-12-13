// Web Worker on the wasm32 build of COLMAP (up to 4 GB of memory).
import createModule from "../wasm/colmap.mjs";
import { serve } from "./worker-core.js";
serve(createModule);
//# sourceMappingURL=worker.js.map