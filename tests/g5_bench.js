// G5 gate on the port mirror (the published demo's code): PSNR of the trainer on reconstructions found in the page
// and on the native PERF-GS reconstructions of the same photos (/port/datasets/ref_<run>: images/ and sparse/0 as the
// native job writes them, undistorted). Results in window.__g5_<key>.
const lib = await import('/port/demo/src/index.js');
const hf = await import('/port/tests/hf_bench.js');

/** The demo's 63 Truck photos (every fourth). */
export async function truckSample() {
  const names = await (await fetch('/port/demo/samples/truck/files.json')).json();
  return Promise.all(names.map(async n => [n, await (await fetch('/port/demo/samples/truck/' + n)).blob()]));
}

/** All 251 Truck photos from the mirror's dataset. */
export async function truckAll() {
  const list = (await (await fetch('/port/datasets/truck/files.txt')).text()).split(/\r?\n/).map(s => s.trim().replace(/^images\//, '')).filter(s => /\.(jpe?g|png)$/i.test(s)).sort();
  const out = [];
  for (let i = 0; i < list.length; i += 16) out.push(...await Promise.all(list.slice(i, i + 16).map(async n => [n, await (await fetch('/port/datasets/truck/images/' + n)).blob()])));
  return out;
}

/** A native reconstruction as files (images/, sparse/0/), optionally only the photos in keep. */
export async function nativeFiles(run, keep = null) {
  const base = `/port/datasets/ref_${run}`;
  const names = (await (await fetch(`${base}/files.txt`)).text()).split(/\r?\n/).map(s => s.trim()).filter(Boolean).map(s => s.replace(/^images\//, ''));
  const files = new Map();
  for (const f of ['cameras.bin', 'images.bin', 'points3D.bin']) files.set('sparse/0/' + f, new Uint8Array(await (await fetch(`${base}/sparse/0/${f}`)).arrayBuffer()));
  const pick = keep ? names.filter(n => keep.has(n)) : names;
  for (let i = 0; i < pick.length; i += 16) await Promise.all(pick.slice(i, i + 16).map(async n => files.set('images/' + n, await (await fetch(`${base}/images/${n}`)).blob())));
  if (keep) files.set('sparse/0/images.bin', hf.subsetImagesBin(files.get('sparse/0/images.bin'), new Set(pick)));
  return files;
}

/**
 * jobs: [{ label, photos: 'sample' | 'all', recon: reconstructScene options } | { label, native: run, keep: 'sample' | null }],
 * each trained with train opts (preset, seed).
 */
export async function g5(key, jobs, { preset = 'balanced', seeds = [42] } = {}) {
  const out = window['__g5_' + key] = { done: false, rows: [] };
  const t0 = performance.now();
  let sample = null, all = null, gt = null;
  for (const job of jobs) {
    const row = { label: job.label, psnr: [] }; out.rows.push(row);
    const t = performance.now();
    try {
      let files;
      if (job.native) {
        sample = sample ?? await truckSample();
        files = await nativeFiles(job.native, job.keep === 'sample' ? new Set(sample.map(p => p[0])) : null);
      } else {
        const photos = job.photos === 'all' ? (all = all ?? await truckAll()) : (sample = sample ?? await truckSample());
        const r = await lib.reconstructScene(photos, { ...job.recon });
        row.summary = { registered: r.summary.registered, points: r.summary.points, verified: r.summary.verified, mapper: r.summary.mapper, cameraModel: r.summary.cameraModel, seconds: r.summary.seconds };
        if (!gt) { const u8 = new Uint8Array(await (await fetch('/port/datasets/truck/sparse/0/images.bin')).arrayBuffer()); gt = hf.gtFromImagesBin(u8); }
        row.poses = hf.poseCompare(r.reconstruction, gt);
        files = r.files;
      }
      for (const seed of seeds) {
        const res = await hf.train(files, { preset, ds: 1, seed });
        row.psnr.push(res.psnr); row.size = res.size; row.views = res.views; row.trainSeconds = res.seconds;
      }
    } catch (e) { row.error = String(e.stack || e); }
    row.seconds = +((performance.now() - t) / 1000).toFixed(1);
  }
  out.seconds = +((performance.now() - t0) / 1000).toFixed(1);
  out.done = true;
  return out;
}
