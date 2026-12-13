// Web Worker on the colmap64-simd-mt build of COLMAP (see native/build.sh: 64 = Memory64,
// simd = 128-bit SIMD, mt = pthreads, which need a cross-origin isolated page).
import createModule from "../wasm/colmap64-simd-mt.mjs";
import { serve } from "./worker-core.js";
serve(createModule);
//# sourceMappingURL=worker64-simd-mt.js.map