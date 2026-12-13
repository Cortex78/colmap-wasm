// A bundle adjustment problem dumped by the native GLOMAP reference (glomap_run with GLOMAP_DUMP_BA), solved on WebGPU
// and by the double-precision reference, with their iteration logs. In a page served from the port mirror:
// const t = await import('/port/tests/ba_dump.js'); await t.solveDump('/port/datasets/ba/ba_6.bin'); window.__bad.
const lib = await import('/port/demo/vendor/colmap-wasm/dist/index.js');

export async function loadDump(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  let o = 0;
  const take = (Ctor, n) => { const v = new Ctor(buf.slice(o, o + n * Ctor.BYTES_PER_ELEMENT)); o += n * Ctor.BYTES_PER_ELEMENT; return v; };
  const h = take(Float64Array, 19), [nf, nc, np, no, nparams] = h;
  return {
    frames: take(Float64Array, 7 * nf), frameMode: take(Int32Array, nf), frameFixed: take(Int32Array, nf),
    cameraModel: take(Int32Array, nc), cameraOffset: take(Int32Array, nc + 1), cameraParams: take(Float64Array, nparams),
    cameraVariable: take(Uint8Array, nparams), points: take(Float64Array, 3 * np), pointConstant: take(Uint8Array, np),
    obsFrame: take(Uint32Array, no), obsCamera: take(Uint32Array, no), obsPoint: take(Uint32Array, no), obsXy: take(Float64Array, 2 * no),
    loss: h[5], lossScale: h[6], maxIterations: h[7], functionTolerance: h[8], gradientTolerance: h[9], parameterTolerance: h[10],
    maxInvalidSteps: h[11], initialRadius: h[12], maxRadius: h[13], minRadius: h[14], minRelativeDecrease: h[15],
    minDiagonal: h[16], maxDiagonal: h[17], jacobiScaling: h[18] > 0,
  };
}

export async function solveDump(url, { cpu = true } = {}) {
  const out = window.__bad = { url, done: false, logs: [] };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
    const p = await loadDump(url);
    out.size = { frames: p.frameMode.length, points: p.pointConstant.length, obs: p.obsPoint.length, modes: [...new Set(p.frameMode)] };
    const g = await lib.solveBundleGpu(p, device, { log: l => out.logs.push('gpu ' + l) });
    out.gpu = { termination: g.termination, message: g.message, initial: g.initialCost, final: g.finalCost, iterations: g.iterations, successful: g.successful, seconds: g.seconds.total };
    if (cpu) {
      const q = await loadDump(url);
      const c = lib.solveBundleCpu(q, l => out.logs.push('cpu ' + l));
      out.cpu = { termination: c.termination, message: c.message, initial: c.initialCost, final: c.finalCost, iterations: c.iterations, successful: c.successful, seconds: c.seconds.total };
    }
    device.destroy();
  } catch (e) { out.error = String(e.stack || e); }
  out.done = true;
  return out;
}
