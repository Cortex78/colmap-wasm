// Web Worker on the colmap-simd-mt build of COLMAP (see native/build.sh: 64 = Memory64,
// simd = 128-bit SIMD, mt = pthreads, which need a cross-origin isolated page).
import createModule from "../wasm/colmap-simd-mt.mjs";
import { serve } from "./worker-core.js";
serve(createModule);
//# sourceMappingURL=worker-simd-mt.js.map