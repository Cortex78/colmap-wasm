// Web Worker on GLOMAP 1.2.0's wasm32 build (glomap-jspi: wasm exceptions, JSPI; Chrome 137+).
import createModule from "../wasm/glomap-jspi.mjs";
import { serveGlomap } from "./glomap-core.js";
serveGlomap(createModule);
//# sourceMappingURL=glomap-worker.js.map