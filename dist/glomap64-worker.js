// Web Worker on GLOMAP 1.2.0's wasm64 build (glomap64-jspi: Memory64 up to 16 GB, JSPI; Chrome 137+).
import createModule from "../wasm/glomap64-jspi.mjs";
import { serveGlomap } from "./glomap-core.js";
serveGlomap(createModule);
//# sourceMappingURL=glomap64-worker.js.map