// Web Worker on the wasm32 build of COLMAP (up to 4 GB of memory).
import createModule from "../wasm/colmap.js";
import { serve } from "./worker-core.js";
serve(createModule);
