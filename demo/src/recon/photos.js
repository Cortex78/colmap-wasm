// PERF-GS WebGPU port: photos to a COLMAP model inside the browser, the step trainer/frontend/reconstruction/pipeline.py
// reconstruct() runs with the colmap and glomap binaries. colmap-wasm (BSD-3-Clause, vendor/colmap-wasm, built from the
// fork Cortex78/colmap-wasm) runs COLMAP 4.2.1's SIFT extraction in module workers, SIFT matching on WebGPU and COLMAP's
// geometric verification in a pool of workers; then GLOMAP 1.2.0 (`glomap mapper`, on the COLMAP and PoseLib it pins)
// maps the verified database in its own worker, with its relative poses in a worker pool and its global positioning and
// bundle adjustment on WebGPU in double-float; COLMAP's image_undistorter follows (src/undistort.ts in colmap-wasm, in
// workers here). The result is a SceneFiles map that the trainer reads like any COLMAP scene: the undistorted photos
// under images/, the PINHOLE model under sparse/0/. mapper 'colmap' maps with COLMAP 4.2.1's global mapper instead.
//
// Geometric verification is the long stage of an exhaustive run: a pair whose matches are mostly chance runs RANSAC to
// its trial limit (Truck, 251 photos: 31,375 pairs take 417 s in twelve workers). verify 'neighbours' sends a pair to
// verification only when each of its photos ranks the other among its eight best-matched partners (mutual nearest
// neighbours by match count), widening the rank until the pair graph is connected. verify 'all' is COLMAP's exhaustive
// run; on Truck its pairs between opposite sides of the vehicle fold about 76 of the 251 cameras over by 176 to 179
// degrees, with either mapper, as in four of five native PERF-GS runs, where the partner pairs give every camera within
// 0.2 degrees of the published model.

import { extractFeatures, reconstruct, SiftMatcher, toColmapBinary, exhaustivePairs, sequentialPairs, supportsMemory64, supportsThreads, supportsJSPI,
  undistortCamera, undistortPoint } from '../../vendor/colmap-wasm/dist/index.js';

export { supportsMemory64, supportsThreads };

const IMAGE_EXT = /\.(jpe?g|png)$/i;                       // pipeline.py _IMAGE_EXTS
const SPARSE_FILE = /(^|\/)sparse\/0\/(cameras|images|points3D)\.(bin|txt)$/i;

/** Python's str ordering (code points), as sorted() orders the image list. */
const byName = (a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);

/**
 * pipeline.py classify_dataset on a path -> data map or FileList: 'colmap' (a sparse model the trainer can read),
 * 'images' (photos directly in the folder or in its images/ subfolder), or 'unknown'.
 * @returns {{kind: 'colmap' | 'images' | 'unknown', photos: Array<[string, Blob]>}}
 */
export function classifyFiles(files) {
  const entries = (files instanceof Map ? [...files.entries()]
    : [...files].map(f => [f.webkitRelativePath || f.relativePath || f.name, f]))
    .map(([p, v]) => [String(p).replace(/\\/g, '/').replace(/^(\.\/|\/)+/, ''), v]);
  if (entries.some(([p]) => SPARSE_FILE.test(p))) return { kind: 'colmap', photos: [] };
  // The chosen folder is the common first path segment when every path has one.
  const first = entries.map(([p]) => (p.includes('/') ? p.split('/')[0] + '/' : ''));
  const root = first.length && first.every(f => f && f === first[0]) ? first[0] : '';
  const direct = dir => entries.filter(([p, v]) => p.startsWith(dir) && !p.slice(dir.length).includes('/') && IMAGE_EXT.test(p) && v)
    .map(([p, v]) => [p.slice(dir.length), v]);
  let photos = direct(root + 'images/');
  if (!photos.length) photos = direct(root);
  photos.sort(byName);
  return { kind: photos.length ? 'images' : 'unknown', photos };
}

/**
 * The matched pairs that go to geometric verification under verify 'neighbours': pairs with at least minMatches matches
 * that both photos rank among their k best-matched partners, with k widened (up to maxK) until every photo that has any
 * candidate pair sits in one connected graph.
 */
export function neighbourPairs(matches, n, { k = 8, maxK = 32, minMatches = 15 } = {}) {
  const ranked = Array.from({ length: n }, () => []);
  matches.forEach((m, i) => { const c = m.ia.length; if (c >= minMatches) { ranked[m.a].push([c, i]); ranked[m.b].push([c, i]); } });
  for (const list of ranked) list.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
  const present = ranked.filter(l => l.length).length;
  for (let K = k; ; K += 4) {
    const top = ranked.map(l => new Set(l.slice(0, K).map(([, i]) => i)));
    const kept = matches.filter((m, i) => top[m.a].has(i) && top[m.b].has(i));
    const parent = Array.from({ length: n }, (_, i) => i), find = x => (parent[x] === x ? x : (parent[x] = find(parent[x])));
    for (const m of kept) parent[find(m.a)] = find(m.b);
    const roots = new Set(ranked.map((l, i) => (l.length ? find(i) : -1)).filter(r => r >= 0));
    if (roots.size <= 1 || K >= maxK || present === 0) return kept;
  }
}

/**
 * Partner retrieval before full matching: every pair is matched on the `coarse` largest-scale features of each photo
 * (a few hundred, so the whole pass costs little) and each photo ranks its partners by that count. Only the pairs in
 * which a photo has the other among its `candidates` best are matched on all features, and the rank widens (by
 * `candidates` again, up to every pair) until the pairs with at least `minMatches` full matches connect every photo,
 * as they do with exhaustive matching. It stands where COLMAP would use its vocabulary-tree matcher.
 *
 * Kitchen (279 photos), against the 2,186 pairs that mutual best partners pick from exhaustive matching: the 16 best
 * partners by the 512 largest features hold 93 % of them, 24 hold 99.9 %, 32 hold all and the same 2,186 come out.
 * Features taken evenly across scales, or at random, hold fewer (93 % at 32). 32 is the default.
 * @returns {Promise<{matched: Array<[number, number]>, matches: object[], rank: number}>}
 */
async function retrieveAndMatch(matcher, features, pairs, { coarse = 512, candidates = 32, minMatches = 15, onProgress } = {}) {
  const n = features.length, small = features.map(f => strongest(f, coarse).descriptors);
  const counts = await matcher.match(small, pairs, { onProgress });
  const ranked = Array.from({ length: n }, () => []);
  counts.forEach(m => { const c = m.ia.length; if (c > 0) { ranked[m.a].push([c, m.b]); ranked[m.b].push([c, m.a]); } });
  for (const list of ranked) list.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
  const full = features.map(f => f.descriptors), done = new Set(), matches = [];
  for (let K = candidates; ; K += candidates) {
    const fresh = [];
    ranked.forEach((list, i) => list.slice(0, K).forEach(([, j]) => {
      const key = i < j ? i * n + j : j * n + i;
      if (!done.has(key)) { done.add(key); fresh.push([Math.min(i, j), Math.max(i, j)]); }
    }));
    if (fresh.length) matches.push(...await matcher.match(full, fresh.sort((a, b) => a[0] - b[0] || a[1] - b[1]), { onProgress }));
    // Connected on the pairs that verification will consider, over the photos that have any such pair?
    const parent = Array.from({ length: n }, (_, i) => i), find = x => (parent[x] === x ? x : (parent[x] = find(parent[x])));
    const linked = new Set();
    for (const m of matches) if (m.ia.length >= minMatches) { parent[find(m.a)] = find(m.b); linked.add(m.a); linked.add(m.b); }
    const roots = new Set([...linked].map(find));
    if (roots.size <= 1 || done.size >= pairs.length || K >= n) {
      matches.sort((x, y) => x.a - y.a || x.b - y.b);
      return { matched: matches.map(m => [m.a, m.b]), matches, rank: K };
    }
  }
}

/** SIFT workers: one per core but one, fewer for large photos (each worker holds a few hundred MB on 3200 px images). */
async function workerCount(photo) {
  const cores = Math.max(1, (navigator.hardwareConcurrency || 4) - 1);
  try {
    const b = await createImageBitmap(photo), side = Math.max(b.width, b.height); b.close();
    return Math.min(cores, side <= 1600 ? 16 : side <= 3200 ? 8 : 6);
  } catch { return Math.min(cores, 6); }
}

/**
 * SIFT on photos reduced so that their longer side is at most maxSide (COLMAP's SiftExtraction.max_image_size; the
 * workers apply 3200 themselves), with the keypoints scaled back to the full photo as COLMAP's ScaleKeypoints does.
 * The photos are reduced in batches so that only one batch of bitmaps is held at a time.
 */
async function extractReduced(images, maxSide, { workers, sift, signal, onProgress }) {
  const out = [], batch = 48;
  for (let at = 0; at < images.length; at += batch) {
    const part = await Promise.all(images.slice(at, at + batch).map(async ({ name, data }) => {
      const as = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
      const full = await createImageBitmap(data, as), W = full.width, H = full.height, s = Math.min(1, maxSide / Math.max(W, H));
      if (s === 1) return { name, data: full, W, H };
      const small = await createImageBitmap(full, { ...as, resizeWidth: Math.round(W * s), resizeHeight: Math.round(H * s), resizeQuality: 'high' });
      full.close();
      return { name, data: small, W, H };
    }));
    let feats;
    try { feats = await extractFeatures(part, { workers, sift, signal, onProgress: (done) => onProgress?.(at + done, images.length) }); }
    finally { part.forEach(p => p.data.close()); }
    feats.forEach((f, i) => {
      const { W, H } = part[i], sx = W / f.width, sy = H / f.height, kp = f.keypoints;
      if (sx !== 1 || sy !== 1) for (let k = 0; k < kp.length; k += 6) { kp[k] *= sx; kp[k + 1] *= sy; kp[k + 2] *= sx; kp[k + 3] *= sy; kp[k + 4] *= sx; kp[k + 5] *= sy; }
      out.push({ ...f, width: W, height: H });
    });
  }
  return out;
}

/** The n keypoints of largest scale (the area of their affine shape), as COLMAP's max_num_features keeps the coarsest. */
function strongest(f, n) {
  if (f.count <= n) return f;
  const kp = f.keypoints, area = new Float64Array(f.count);
  for (let i = 0; i < f.count; i++) { const k = 6 * i; area[i] = Math.abs(kp[k + 2] * kp[k + 5] - kp[k + 3] * kp[k + 4]); }
  const keep = Array.from({ length: f.count }, (_, i) => i).sort((a, b) => area[b] - area[a] || a - b).slice(0, n).sort((a, b) => a - b);
  const out = { ...f, count: n, keypoints: new Float32Array(6 * n), descriptors: new Uint8Array(128 * n), colors: new Uint8Array(3 * n) };
  keep.forEach((i, j) => { out.keypoints.set(kp.subarray(6 * i, 6 * i + 6), 6 * j); out.descriptors.set(f.descriptors.subarray(128 * i, 128 * i + 128), 128 * j); out.colors.set(f.colors.subarray(3 * i, 3 * i + 3), 3 * j); });
  return out;
}

/**
 * Camera poses and sparse points of a set of photos, COLMAP-style, in the browser.
 * @param {Array<[string, Blob]>} photos name -> image file, in COLMAP's order (classifyFiles sorts them)
 * @param {{pairs?: 'exhaustive' | 'sequential', verify?: 'auto' | 'all' | 'neighbours', partners?: number, siftSize?: number | null,
 *   maxFeatures?: number | null, features?: object[] | null, retrieval?: 'auto' | boolean | {coarse?: number, candidates?: number},
 *   memory64?: boolean | 'auto', maxTracks?: number | null,
 *   variant?: 'auto' | '' | '64' | '-simd' | '-simd-mt' | '64-simd-mt', threads?: number | null,
 *   positioningSolver?: 'sparse_schur' | 'iterative_schur' | 'cgnr' | 'sparse_normal_cholesky' | null,
 *   positioningOrdering?: boolean, verbose?: boolean, positioning?: 'auto' | 'gpu' | 'wasm',
 *   centreSolve?: 'gpu' | 'cpu' | 'check', pairWorkers?: number | 'auto', bundleAdjustment?: 'auto' | 'gpu' | 'cpu' | 'check' | 'wasm',
 *   cameraModel?: 'simple_pinhole' | 'simple_radial_per_image' | 'simple_radial' | 'simple_pinhole_per_image' | null,
 *   mapper?: 'glomap' | 'colmap', sift?: 'gpu' | 'cpu',
 *   workers?: number, seed?: number,
 *   signal?: AbortSignal | null, onProgress?: (p: {stage: 'features' | 'matching' | 'mapping', done: number, total: number}) => void,
 *   onLog?: (line: string) => void}} [o]  verify 'auto': 'all' up to 300 pairs (25 photos exhaustive), else 'neighbours'
 * @returns {Promise<{files: Map<string, Blob | Uint8Array>, model: object, reconstruction: object, summary: object}>}
 */
export async function reconstructScene(photos, { pairs: pairMode = 'exhaustive', verify = 'auto', partners = 8, retrieval = 'auto', siftSize = null, maxFeatures = null, memory64 = 'auto', maxTracks = null, variant = 'auto', threads = null,
  positioningSolver = 'iterative_schur', positioningOrdering = false, verbose = false, positioning = 'auto', centreSolve = 'gpu', pairWorkers = 'auto',
  bundleAdjustment = 'auto', cameraModel = null, mapper = 'glomap', sift = 'gpu', features: given = null, workers = null, seed = 0, signal = null,
  alpha = 'ignore', onProgress = null, onLog = null } = {}) {
  if (photos.length < 2) throw new Error(`Reconstruction needs at least two photos; this folder has ${photos.length}.`);
  // mapper 'glomap': PERF-GS's front end (pipeline.py): a SIMPLE_RADIAL camera per photo as colmap feature_extractor
  // makes them, `glomap mapper` (GLOMAP 1.2.0) on the verified database, then colmap image_undistorter. It needs the
  // JSPI builds (Chrome 137+); without them the demo maps with COLMAP's global mapper. 'colmap': COLMAP 4.2.1's
  // global mapper, one SIMPLE_PINHOLE camera. verify 'all' verifies every pair, as colmap exhaustive_matcher does;
  // on Truck that set folds about 76 of 251 cameras over by 176 to 179 degrees, natively (four of five PERF-GS runs)
  // as here, with either mapper, so 'auto' verifies best-matched partners above 300 pairs.
  if (mapper === 'glomap' && !supportsJSPI()) {
    onLog?.('GLOMAP needs JavaScript Promise Integration (Chrome 137+); mapping with COLMAP\'s global mapper instead');
    mapper = 'colmap';
  }
  const glomap = mapper === 'glomap';
  cameraModel ??= glomap ? 'simple_radial_per_image' : 'simple_pinhole';
  const images = photos.map(([name, data]) => ({ name, data })), names = photos.map(([name]) => name), n = photos.length;
  const t0 = performance.now();
  // sift 'gpu': SiftGPU's CUDA path in WGSL, as feature_extractor runs on a CUDA machine (PERF-GS's default); 'cpu':
  // COLMAP's CPU SIFT in WebAssembly, identical to native's CPU run.
  if (sift === 'gpu' && !navigator.gpu) sift = 'cpu';
  // alpha 'ignore' (COLMAP, PERF-GS): a photo's alpha channel is dropped and its colours are used as stored. 'mask':
  // SIFT sees each photo composited over black and keeps no keypoint where it is not fully opaque, and the undistorted
  // photos keep their alpha, for training against it (w_alpha, alpha_premultiply).
  const featureOptions = { workers: workers ?? (sift === 'gpu' ? 2 : await workerCount(photos[0][1])), sift, alpha, signal, onProgress: (done, total) => onProgress?.({ stage: 'features', done, total }) };
  // A failed mapping hands its features back on the error (error.features), so that a retry can skip SIFT.
  const found = given ?? (siftSize ? await extractReduced(images, siftSize, featureOptions) : await extractFeatures(images, featureOptions));
  const features = maxFeatures ? found.map(f => strongest(f, maxFeatures)) : found;
  const t1 = performance.now();
  const pairs = pairMode === 'sequential' ? sequentialPairs(n) : exhaustivePairs(n);
  // retrieval 'auto': partner retrieval first when the exhaustive pairs would go to 'neighbours' verification anyway.
  const retrieve = retrieval === 'auto' ? pairMode === 'exhaustive' && verify !== 'all' && pairs.length > 300 : !!retrieval;
  const matcher = await SiftMatcher.create();
  let matches, matched = pairs;
  try {
    const progress = (done, total) => onProgress?.({ stage: 'matching', done, total });
    if (retrieve) {
      const o = typeof retrieval === 'object' ? retrieval : {};
      const r = await retrieveAndMatch(matcher, features, pairs, { ...o, onProgress: progress });
      ({ matched, matches } = r);
      onLog?.(`${matched.length.toLocaleString('en-GB')} of ${pairs.length.toLocaleString('en-GB')} pairs kept by partner retrieval on the ${o.coarse ?? 512} largest features (${r.rank} best partners per photo)`);
    } else matches = await matcher.match(features.map(f => f.descriptors), matched, { onProgress: progress });
  }
  finally { matcher.destroy(); }
  if (signal?.aborted) throw new DOMException('cancelled', 'AbortError');
  const mode = verify === 'auto' ? (pairs.length <= 300 ? 'all' : 'neighbours') : verify;
  const verified = mode === 'neighbours' ? neighbourPairs(matches, n, { k: partners }) : matches;
  onLog?.(`${matches.length.toLocaleString('en-GB')} pairs matched; ${verified.length.toLocaleString('en-GB')} sent to geometric verification (${mode === 'neighbours' ? 'mutual best-matched partners' : 'all pairs'})`);
  const t2 = performance.now();
  onProgress?.({ stage: 'mapping', done: 0, total: 1 });
  // memory64 'auto': the 64-bit build (slower: Garden maps in 662 s there against 504 s on the 32-bit build) only where
  // the 4 GB of the 32-bit build will not do. COLMAP held 2.8 GB for Garden's 2.3 million keypoints and 6.0 GB for
  // Kitchen's 4.5 million, so 3 million keypoints is the line.
  const keypoints = features.reduce((s, f) => s + f.count, 0);
  const wide = memory64 === 'auto' ? supportsMemory64() && keypoints > 3e6 : !!memory64;
  if (memory64 === 'auto') onLog?.(`${keypoints.toLocaleString('en-GB')} keypoints: mapping on the ${wide ? '64-bit (16 GB)' : '32-bit (4 GB)'} build of COLMAP`);
  // variant 'auto': the single-threaded builds. Threads cut global positioning (Garden 311 s on 16 threads against
  // 2,082 s on one) but not the whole mapper: Kitchen maps in 1,506 s on 16 threads against 1,429 s on one, with
  // twice the memory (11.3 GB). The threaded builds ('-simd-mt', '64-simd-mt') need a cross-origin isolated page.
  // positioningSolver 'iterative_schur': the same poses and points as COLMAP's sparse_schur on Garden and Kitchen,
  // with a positioning solve about twice as fast (Garden 163 s against 311 s, Kitchen 442 s against 912 s).
  // positioning 'auto': global positioning on WebGPU through the JSPI builds where the browser has JSPI (Chrome 137+)
  // and WebGPU; 'wasm' keeps it in COLMAP's Ceres. The GPU solver takes Ceres' steps (docs/gpu-positioning.md).
  const gpu = glomap || positioning === 'gpu' || (positioning === 'auto' && supportsJSPI() && !!navigator.gpu);
  const build = variant === 'auto' ? (gpu ? (wide ? '64-jspi' : '-jspi') : (wide ? '64' : '')) : variant;
  const external = build.endsWith('-jspi') && positioning !== 'wasm';
  // On the JSPI builds, geometric verification and view-graph calibration's relative poses run in a pool of workers
  // (pairWorkers 'auto': the cores less two, at most 12), and bundle adjustment on WebGPU in double-float
  // (bundleAdjustment 'auto' = 'gpu' there; 'wasm' keeps it in Ceres). Both give COLMAP's results (docs/gpu-bundle-adjustment.md).
  const ba = build.endsWith('-jspi') && bundleAdjustment !== 'wasm' ? (bundleAdjustment === 'auto' ? 'gpu' : bundleAdjustment) : undefined;
  if (variant === 'auto' && build.endsWith('-mt')) onLog?.(`mapping on ${threads ?? navigator.hardwareConcurrency} threads`);
  let rec;
  // Global positioning starts from random centres (the seed), and on some inputs it collapses: every photo gets a pose
  // but the scene shrinks to a point and the filters after bundle adjustment leave a handful of points (12 of 7,833
  // tracks on one test set, where seeds 1 and 2 keep 7,851 and 7,870). Such a result maps again with the next seed.
  for (let attempt = 0; ; attempt++) {
    let r;
    try {
      r = await reconstruct(names, features, verified, { mapper, seed: seed + attempt, onLog, signal, variant: build, maxTracks: maxTracks ?? undefined,
        threads: threads ?? undefined, positioningSolver: positioningSolver ?? undefined, positioningOrdering, verbose,
        externalPositioning: external, centreSolve, pairWorkers, bundleAdjustment: ba, cameraModel });
    }
    catch (e) { if (e && typeof e === 'object') { e.features = found; e.memory64 = wide; } throw e; }
    if (!rec || r.points.length > rec.points.length) rec = r;
    const posed = rec.images.filter(im => im.registered).length;
    if (attempt >= 2 || posed < 2 || rec.points.length >= 5 * posed) break;
    onLog?.(`${posed} photos posed but only ${rec.points.length} points kept: global positioning collapsed; mapping again with seed ${seed + attempt + 1}`);
  }
  onProgress?.({ stage: 'mapping', done: 1, total: 1 });
  const t3 = performance.now();
  const registered = rec.images.filter(im => im.registered).length;
  if (registered < 2) throw new Error(`The photos could not be tied together: ${registered} of ${n} got a camera pose.`);
  // Radial cameras: COLMAP's image_undistorter, as pipeline.py runs it before training (PINHOLE cameras, the photos
  // resampled into them, keypoints moved); pinhole cameras need none.
  let model, files = new Map(), undistorted = null;
  if (/radial/.test(cameraModel)) {
    const t = performance.now();
    undistorted = await undistortScene(photos, rec, features, signal, alpha === 'mask');
    model = undistorted.model;
    for (const [name, data] of undistorted.images) files.set('images/' + name, data);
    onLog?.(`undistorted ${undistorted.images.size} photos into PINHOLE cameras in ${((performance.now() - t) / 1000).toFixed(1)} s`);
  } else {
    model = toColmapBinary(rec, features);
    for (const [name, data] of photos) files.set('images/' + name, data);
  }
  for (const [name, bytes] of Object.entries(model)) files.set('sparse/0/' + name, bytes);
  return { files, model, reconstruction: rec, features: found, summary: { photos: n, registered, points: rec.points.length, keypoints,
    matches: matches.reduce((s, m) => s + m.ia.length, 0), pairs: pairs.length, matched: matched.length, verified: verified.length, verify: mode, retrieval: retrieve, siftSize, maxFeatures, memory64: wide, maxTracks, variant: build, threads, positioningSolver, positioning: external ? 'gpu' : 'wasm', bundleAdjustment: ba ?? 'wasm', pairWorkers: build.endsWith('-jspi') ? pairWorkers : 0, mapper, sift: given ? null : sift, cameraModel, camera: rec.camera,
    undistortedCamera: undistorted?.first ?? null,
    seconds: { features: (t1 - t0) / 1000, matching: (t2 - t1) / 1000, mapping: (t3 - t2) / 1000 } } };
}

/**
 * colmap image_undistorter on the registered photos (UndistortCameraOptions defaults, bilinear warp, JPEG at quality 100 as
 * COLMAP writes it, PNG kept PNG): the undistorted photos and the model with PINHOLE cameras and keypoints moved into them.
 */
async function undistortScene(photos, rec, features, signal, keepAlpha = false) {
  const images = new Map(), und = new Map(), jobs = [];
  // A shared camera stays one camera, as COLMAP's undistorter writes it (PERF-GS fits the lens only on a model with one).
  const shared = !rec.images.some(im => im.registered && im.camera), sharedPin = shared ? undistortCamera(rec.camera) : null;
  for (let i = 0; i < rec.images.length; i++) {
    const im = rec.images[i];
    if (!im.registered) continue;
    const cam = im.camera ?? rec.camera, pin = sharedPin ?? undistortCamera(cam);
    und.set(i, { cam, pin });
    jobs.push(i);
  }
  // One photo per message in a pool of workers (decoding, the warp and JPEG encoding are per photo).
  const size = Math.max(1, Math.min(jobs.length, (navigator.hardwareConcurrency || 4) - 1, 12));
  const pool = Array.from({ length: size }, () => new Worker(new URL('./undistort-worker.js', import.meta.url), { type: 'module' }));
  const out = new Array(jobs.length);
  let next = 0;
  try {
    await Promise.all(pool.map(w => (async () => {
      while (next < jobs.length) {
        if (signal?.aborted) throw new DOMException('cancelled', 'AbortError');
        const k = next++, i = jobs[k], [name, blob] = photos[i], { cam, pin } = und.get(i);
        out[k] = await new Promise((resolve, reject) => {
          w.onmessage = ({ data }) => (data.error ? reject(new Error(`undistorting ${name}: ${data.error}`)) : resolve(data.out));
          w.onerror = e => reject(new Error(`undistorting ${name}: ${e.message || 'the worker stopped'}`));
          w.postMessage({ id: k, name, blob, cam, pin, keepAlpha });
        });
      }
    })()));
  } finally { pool.forEach(w => w.terminate()); }
  jobs.forEach((i, k) => images.set(photos[i][0], out[k]));
  const first = und.values().next().value?.pin ?? null;
  const model = { ...rec, camera: first ?? rec.camera, images: rec.images.map((im, i) => (und.has(i) && !shared ? { ...im, camera: und.get(i).pin } : im)) };
  const files = toColmapBinary(model, features, (i, x, y) => { const u = und.get(i); return u ? undistortPoint(u.cam, u.pin, x, y) : [x, y]; });
  return { images, model: files, first };
}
