// SiftGPU on WebGPU against native COLMAP 4.2.1's SiftGPU (CUDA) runs and its CPU SIFT on Truck photos.
// Native features: /port/datasets/sift_ref/<run>/<name>.kp (n x 6 float32) and .desc (n x 128 uint8),
// exported from each reference run's database_after_features.db. Results in window.__sg_<key>.
const cw = await import('/port/demo/vendor/colmap-wasm/dist/index.js');
const est = await import('/port/demo/vendor/colmap-wasm/dist/estimate.js');

async function native(run, name) {
  const kp = new Float32Array(await (await fetch(`/port/datasets/sift_ref/${run}/${name}.kp`)).arrayBuffer());
  const desc = new Uint8Array(await (await fetch(`/port/datasets/sift_ref/${run}/${name}.desc`)).arrayBuffer());
  return { keypoints: kp, descriptors: desc, count: kp.length / 6 };
}

// Native SiftGPU on this machine leaves some keypoints at the image origin (unwritten list entries).
const valid = (f, i) => !(f.keypoints[6 * i] < 1.5 && f.keypoints[6 * i + 1] < 1.5);
const scaleOf = (f, i) => Math.hypot(f.keypoints[6 * i + 2], f.keypoints[6 * i + 4]);
const angleOf = (f, i) => Math.atan2(f.keypoints[6 * i + 4], f.keypoints[6 * i + 2]);

/** Share of a's keypoints with one in b within `px` pixels, scale within 10 %, orientation within 10 degrees; descriptor distance of those. */
export function overlap(a, b, { px = 1, scaleTol = 0.1, angTol = 10 } = {}) {
  const cell = 4, grid = new Map();
  for (let j = 0; j < b.count; j++) {
    if (!valid(b, j)) continue;
    const k = `${Math.floor(b.keypoints[6 * j] / cell)},${Math.floor(b.keypoints[6 * j + 1] / cell)}`;
    (grid.get(k) ?? grid.set(k, []).get(k)).push(j);
  }
  let n = 0, hit = 0, posHit = 0; const dists = [];
  for (let i = 0; i < a.count; i++) {
    if (!valid(a, i)) continue;
    n++;
    const x = a.keypoints[6 * i], y = a.keypoints[6 * i + 1], s = scaleOf(a, i), o = angleOf(a, i);
    let best = -1, bestD = Infinity, anyPos = false;
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const j of grid.get(`${cx + dx},${cy + dy}`) ?? []) {
      const d = Math.hypot(b.keypoints[6 * j] - x, b.keypoints[6 * j + 1] - y);
      if (d > px) continue;
      if (Math.abs(scaleOf(b, j) / s - 1) > scaleTol) continue;
      anyPos = true;
      let da = Math.abs(angleOf(b, j) - o) * 180 / Math.PI; if (da > 180) da = 360 - da;
      if (da > angTol) continue;
      if (d < bestD) { bestD = d; best = j; }
    }
    if (anyPos) posHit++;
    if (best >= 0) {
      hit++;
      let s2 = 0;
      for (let k = 0; k < 128; k++) { const e = a.descriptors[128 * i + k] - b.descriptors[128 * best + k]; s2 += e * e; }
      dists.push(Math.sqrt(s2));
    }
  }
  dists.sort((p, q) => p - q);
  return { n, positionScale: +(posHit / n).toFixed(3), withOrientation: +(hit / n).toFixed(3), descMedian: dists.length ? +dists[dists.length >> 1].toFixed(1) : null };
}

export async function compare(key, names, { runs = ['gpu1', 'gpu2'], cpu = true } = {}) {
  const out = window['__sg_' + key] = { done: false, rows: [] };
  try {
    const photos = await Promise.all(names.map(async n => ({ name: n, data: await (await fetch('/port/datasets/truck/images/' + n)).blob() })));
    let t = performance.now();
    const gpu = await est.extractFeatures(photos, { sift: 'gpu' });
    out.gpuSeconds = +((performance.now() - t) / 1000).toFixed(2);
    let cpuF = null;
    if (cpu) { t = performance.now(); cpuF = await est.extractFeatures(photos, {}); out.cpuSeconds = +((performance.now() - t) / 1000).toFixed(2); }
    for (let i = 0; i < names.length; i++) {
      const row = { name: names[i], gpu: gpu[i].count };
      const nat = {};
      for (const r of [...runs, 'cpu1']) nat[r] = await native(r, names[i]);
      for (const r of runs) {
        row[r] = { count: nat[r].count, valid: Array.from({ length: nat[r].count }, (_, k) => valid(nat[r], k)).filter(Boolean).length,
          ours_in_native: overlap(gpu[i], nat[r]), native_in_ours: overlap(nat[r], gpu[i]) };
      }
      if (runs.length > 1) row.native_runs = overlap(nat[runs[0]], nat[runs[1]]);
      if (cpuF) {
        let same = cpuF[i].count === nat.cpu1.count;
        for (let k = 0; same && k < cpuF[i].keypoints.length; k++) same = cpuF[i].keypoints[k] === nat.cpu1.keypoints[k];
        for (let k = 0; same && k < cpuF[i].descriptors.length; k++) same = cpuF[i].descriptors[k] === nat.cpu1.descriptors[k];
        row.cpu = { count: cpuF[i].count, native: nat.cpu1.count, identical: same, gpu_in_cpu: overlap(gpu[i], cpuF[i]) };
      }
      out.rows.push(row);
    }
    window['__sgfeat_' + key] = gpu;
  } catch (e) { out.error = String(e.stack || e); }
  out.done = true;
  return out;
}
