// PERF-GS WebGPU port: the public library API. Raw COLMAP files and photos in, trained splats out, nothing native at run
// time. It drives src/train/app.js TrainingApplication (trainer/frontend/app.py) with the arguments the PERF-GS CLI
// resolves for a preset (trainer/frontend/cli.py parse_args, trainer/frontend/settings.py preset_values).
import { presetArgs, PRESETS } from './train/schedule.js';
import { TrainingApplication } from './train/app.js';
import { WorkerPool } from './data/workers.js';
import { findSparseDir } from './data/colmap.js';

export { TrainingApplication, HostTarget, psnrImage, pipelineCamera, validateTrainingConfig, ConfigError } from './train/app.js';
export { SceneContext, loadSceneContext } from './train/scene.js';
export { WorkerPool } from './data/workers.js';
export { presetArgs, PRESETS } from './train/schedule.js';
export { loadPly, writeGaussianPly } from './data/ply.js';
export { loadScalarVolume, StbnSpec, buildTable, StbnSampler, pixelsPerTile } from './train/stbn.js';
export { classifyFiles, reconstructScene, neighbourPairs, supportsMemory64, supportsThreads } from './recon/photos.js';
export { decodeImage, sourceHasAlpha } from './data/decode.js';

/**
 * cli.py parse_args for a preset: the preset's values under the explicit flags, then the rule that an explicit
 * lens_strength or natural_vignetting turns auto_lens off.
 * @param {string} preset @param {object} overrides flag values by PERF-GS argument name (e.g. {iters: 3000, downsample: 2})
 */
export function resolveArgs(preset = 'balanced', overrides = {}) {
  if (!(preset in PRESETS)) throw new Error(`unknown preset '${preset}' (${Object.keys(PRESETS).join(', ')})`);
  const args = presetArgs(preset, overrides);
  if (args.lens_strength == null) args.lens_strength = null;
  if (args.lens_strength !== null || args.natural_vignetting) args.auto_lens = false;
  return args;
}

const SPARSE_FILE = /(^|\/)sparse\/(?:0\/)?(?:cameras|images|points3D)\.(?:bin|txt)$/;

/**
 * Scene files as a SceneFiles map (relative POSIX path from the scene directory -> Blob | ArrayBuffer | Uint8Array).
 * Accepts a Map or plain object of path -> data, or a FileList-like iterable of File (webkitRelativePath, relativePath
 * or name gives the path). When every path sits under one folder that holds sparse/, that prefix is removed.
 * @param {Map<string, Blob | ArrayBuffer | Uint8Array> | Record<string, Blob | ArrayBuffer | Uint8Array> | Iterable<File>} files
 * @returns {Map<string, Blob | ArrayBuffer | Uint8Array>}
 */
export function normaliseFiles(files) {
  let entries;
  if (files instanceof Map) entries = [...files.entries()];
  else if (files && typeof files[Symbol.iterator] === 'function') entries = [...files].map(f => [f.webkitRelativePath || f.relativePath || f.name, f]);
  else if (files && typeof files === 'object') entries = Object.entries(files);
  else throw new TypeError('files must be a Map, an object of path -> data or a FileList-like iterable of File');
  entries = entries.map(([p, v]) => [String(p).replace(/\\/g, '/').replace(/^(\.\/|\/)+/, ''), v]);
  const sparse = entries.map(([p]) => p.match(SPARSE_FILE)).find(Boolean);
  if (!sparse) throw new Error('FileNotFoundError: No COLMAP sparse reconstruction found in sparse/0/ (tried text/*.txt, *.txt, *.bin)');
  const root = sparse.input.slice(0, sparse.index + sparse[1].length);
  const out = new Map();
  for (const [p, v] of entries) if (p.startsWith(root)) out.set(p.slice(root.length), v);
  if (findSparseDir(out)[0] === null) throw new Error('FileNotFoundError: No COLMAP sparse reconstruction found in sparse/0/');
  return out;
}

/**
 * Fetch a scene served over HTTP into a SceneFiles map (path -> Blob), for tests and demos.
 * @param {string | URL} baseUrl the scene directory, with or without a trailing slash
 * @param {string[]} listing relative paths, e.g. ['sparse/0/cameras.bin', ..., 'images/000001.jpg']
 * @param {{concurrency?: number, retries?: number, signal?: AbortSignal | null, onFile?: (done: number, total: number) => void}} [o]
 */
export async function loadFilesFromUrl(baseUrl, listing, { concurrency = 12, retries = 3, signal = null, onFile = null } = {}) {
  const base = new URL(String(baseUrl).endsWith('/') ? String(baseUrl) : `${baseUrl}/`, globalThis.location?.href);
  const files = new Map(), todo = listing.map(s => s.trim()).filter(Boolean);
  let done = 0, next = 0;
  const get = async (path) => {
    for (let k = 0; ; k++) {
      try { const r = await fetch(new URL(path, base), { signal }); if (!r.ok) throw new Error(`${r.status} ${path}`); return await r.blob(); }
      catch (e) { if (k >= retries || signal?.aborted) throw e; await new Promise(r => setTimeout(r, 250 * (k + 1))); }
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, todo.length) }, async () => {
    while (next < todo.length) { const p = todo[next++]; files.set(p, await get(p)); onFile?.(++done, todo.length); }
  }));
  return new Map(todo.map(p => [p, files.get(p)]));
}

/**
 * Create a trainer for one scene.
 * @param {{device?: GPUDevice | null, files: any, preset?: string, overrides?: object, manifestUrl?: string | URL | null,
 *   manifest?: object | null, onProgress?: ((event: object) => void) | null, signal?: AbortSignal | null,
 *   workers?: boolean | number, log?: ((line: string) => void) | null}} o
 *   files: see normaliseFiles. overrides: PERF-GS argument names (iters, downsample, seed, max_splats, ...).
 *   manifestUrl: the compiled kernels of the preset's shader specialisation; defaults to build/kernels.<preset>.json
 *   beside this library. onProgress receives {stage, seconds?} as each stage ends and {stage: 'train', step, count,
 *   seconds} while training. workers: false for no Web Workers, a number for a pool size, true for
 *   parallel.py's default_workers_numbers(). stbnVolume: for a sparse run (Ultrafast) with --stbn-source nvidia or file,
 *   the bytes native reads from its .stbn cache or --stbn-file: NVIDIA's STBN.zip or a .npy (Blob, ArrayBuffer or
 *   Uint8Array). The NVIDIA asset is licensed for non-commercial research and evaluation, so it is never bundled.
 */
export function createTrainer({ device = null, files, preset = 'balanced', overrides = {}, manifestUrl = null, manifest = null,
  onProgress = null, signal = null, workers = true, log = null, stbnVolume = null } = {}) {
  const args = resolveArgs(preset, overrides);
  const sceneFiles = normaliseFiles(files);
  const lines = [];
  const say = (line) => { lines.push(line); log?.(line); };
  let pool = null, app = null, prepared = null, trained = null;
  const ensurePool = () => (pool ??= workers ? WorkerPool.create(typeof workers === 'number' ? { size: workers } : {}) : null);
  const makeApp = () => (app ??= new TrainingApplication(args, { files: sceneFiles, device, manifest,
    manifestUrl: manifestUrl ?? new URL(`../build/kernels.${preset}.json`, import.meta.url), pool: ensurePool(), log: say, signal, stbnVolume,
    onStage: (stage, info) => onProgress?.({ stage, ...info }) }));
  let dataReady = null;

  const trainer = {
    args, files: sceneFiles, log: lines,
    get app() { return app; },
    get scene() { return app?.scene ?? null; },
    get timings() { return app?.timings ?? {}; },
    /** app.py _prepare_scene only (COLMAP, split, stereo seeds, targets, auto-lens): no GPU needed. */
    prepareData() { return (dataReady ??= makeApp().prepareScene()); },
    /** app.py prepare_run: the data, then the pipeline, the structure fields and the training loop. */
    prepare() {
      return (prepared ??= (async () => {
        await trainer.prepareData();
        await app.createPipeline(); await app.prepareTextures();
        app.buildTrainingLoop(p => onProgress?.({ stage: 'train', ...p }));
        pool?.terminate(); pool = null; app.pool = null;
      })());
    },
    /** TrainingLoop.run; resolves to {steps, count, seconds, stopReason, densify}. */
    async train({ yieldEvery = 10 } = {}) { await trainer.prepare(); return (trained = await app.train({ yieldEvery })); },
    /** eval_test_psnr_srgb on the held-out views: {psnr, count, perView: [{camera, psnr}]}. */
    async evaluate(o = {}) { await trainer.prepare(); return app.evaluateTestPsnr(o); },
    /** export.py save_ply: the trained splats as a .ply ArrayBuffer. */
    async exportPly() { await trainer.prepare(); return app.savePly(); },
    /** {training, viewer}: the .ply above and the same splats baked for standard viewers (data/ply.js writeViewerPly). */
    async exportPlys() { await trainer.prepare(); return app.savePlys(); },
    /** Render one dataset camera with the current splats: Float32Array RGBA, width * height * 4. */
    async render(cameraIndex) { await trainer.prepare(); return app.pipeline.render(app.camera(cameraIndex)); },
    /** End training after the current step (the viewer's Stop: the run still finalises). */
    stop() { app?.loop?.stop(); },
    /** Release the worker pool. GPU buffers go with the device. */
    dispose() { pool?.terminate(); pool = null; if (app) app.pool = null; },
    get result() { return trained; },
  };
  return trainer;
}
