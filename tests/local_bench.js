// Mapping benchmark on a dataset served by the mirror (/port/datasets/<name>: images/, sparse/0, files.txt), against
// its published model: SIFT once, then each run (reconstructScene options) on the same features. Results in
// window.__local_<key>.runs as each run finishes.
const lib = await import('/port/demo/src/index.js');
const hf = await import('/port/tests/hf_bench.js');

export async function localScene(name, { stride = 1, limit = Infinity } = {}) {
  const base = `/port/datasets/${name}`;
  const list = (await (await fetch(`${base}/files.txt`)).text()).split(/\r?\n/).map(s => s.trim().replace(/^images\//, '')).filter(s => /\.(jpe?g|png)$/i.test(s)).map(s => 'images/' + s).sort();
  const pick = list.filter((_, i) => i % stride === 0).slice(0, limit);
  const photos = [];
  for (let i = 0; i < pick.length; i += 16) photos.push(...await Promise.all(pick.slice(i, i + 16).map(async p => [p.split('/').pop(), await (await fetch(`${base}/${p}`)).blob()])));
  const official = new Map();
  for (const f of ['cameras.bin', 'images.bin', 'points3D.bin']) official.set('sparse/0/' + f, new Uint8Array(await (await fetch(`${base}/sparse/0/${f}`)).arrayBuffer()));
  return { photos, official };
}

export async function benchLocal(key, name, runs, { stride = 1, limit = Infinity, base = {} } = {}) {
  const out = window['__local_' + key] = { done: false, runs: [] };
  const t0 = performance.now();
  try {
    const { photos, official } = await localScene(name, { stride, limit });
    out.photos = photos.length;
    const gt = hf.gtFromImagesBin(official.get('sparse/0/images.bin'));
    let features = null;
    for (const run of runs) {
      const res = { run, logs: [] }; out.runs.push(res);
      const t = performance.now(), stamp = () => +((performance.now() - t) / 1000).toFixed(1);
      try {
        const r = await lib.reconstructScene(photos, { ...base, ...run, features, onLog: l => {
          if (/\[colmap\]|sent to|wasm memory|done in|Running |Reconstruction done|Established|registered|GLOMAP|undistorted|Elapsed time|Filtered/.test(l)) res.logs.push([stamp(), l.trim().slice(0, 200)]);
        } });
        features = features ?? r.features ?? null;
        res.summary = r.summary; res.seconds = stamp();
        res.poses = hf.poseCompare(r.reconstruction, gt);
        window['__rec_' + key + '_' + (out.runs.length - 1)] = r;
      } catch (e) { res.error = String(e.stack || e); if (e?.features) features = e.features; }
    }
  } catch (e) { out.error = String(e.stack || e); }
  out.seconds = +((performance.now() - t0) / 1000).toFixed(1);
  out.done = true;
  return out;
}

/**
 * GLOMAP in the page on a database file the mirror serves (e.g. a native PERF-GS run's database.db), as the demo hands
 * it over, compared with a model directory (the native glomap output). Results in window.__gdb_<key>.
 */
export async function glomapOnDatabase(key, dbUrl, refDir, { relposeWorkers = 12, positioning = 1, bundleAdjustment = 1, memory64 = false, allLogs = false, dumpBundles = false } = {}) {
  const out = window['__gdb_' + key] = { done: false, logs: [] };
  const t0 = performance.now(), stamp = () => +((performance.now() - t0) / 1000).toFixed(1);
  try {
    const database = new Uint8Array(await (await fetch(dbUrl)).arrayBuffer());
    out.bytes = database.length;
    const w = new Worker(new URL(`/port/demo/vendor/colmap-wasm/dist/${memory64 ? 'glomap64-worker.js' : 'glomap-worker.js'}`, location.href), { type: 'module' });
    const files = await new Promise((resolve, reject) => {
      w.onmessage = ({ data }) => {
        if (data.kind === 'log') { if (allLogs || /Running |Reconstruction done|external|relative poses|Elapsed|report|wasm memory|Filtered/.test(data.text)) out.logs.push([stamp(), data.text.trim().slice(0, allLogs ? 400 : 220)]); }
        else if (data.kind === 'error') reject(new Error(data.text));
        else if (data.kind === 'bundle') (window['__gdbba_' + key] ??= []).push(data.problem);
        else resolve(data);
      };
      w.onerror = e => reject(new Error(e.message || 'worker stopped'));
      w.postMessage({ kind: 'glomap', database, relposeWorkers, positioning, bundleAdjustment, dumpBundles }, [database.buffer]);
    });
    w.terminate();
    out.seconds = stamp();
    out.registered = files.registered;
    const { readColmapBinary } = await import('/port/demo/vendor/colmap-wasm/dist/index.js');
    const cmp = await import('/port/tests/compare_models.js');
    const mine = readColmapBinary(files), ref = await cmp.loadModel(refDir);
    out.compare = cmp.compareModels(ref, mine);
    window['__gdbfiles_' + key] = files;
  } catch (e) { out.error = String(e.stack || e); }
  out.done = true;
  return out;
}
