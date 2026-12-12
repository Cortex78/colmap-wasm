// Web Worker on the wasm64 (Memory64) build of COLMAP (up to 16 GB of memory;
// Chrome 133+, Firefox 134+). See supportsMemory64().
import createModule from "../wasm/colmap64.mjs";
import { serve } from "./worker-core.js";
serve(createModule);
//# sourceMappingURL=worker64.js.map