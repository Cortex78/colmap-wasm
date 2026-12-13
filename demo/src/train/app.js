// PERF-GS WebGPU port: what the CLI does between parsing its arguments and step 1, then evaluation and export.
// trainer/frontend/app.py TrainingApplication (prepare_run, _prepare_scene, _prepare_target_dataset,
// _create_pipeline_for_scene, _plan_memory, _prepare_textures, _structure_fields, _create_training_services,
// build_training_loop, _write_final_test_psnr), trainer/config/validation.py validate_training_config,
// trainer/frontend/evaluation/evaluation.py eval_test_psnr_srgb, trainer/common/metrics.py psnr and
// trainer/backend/export.py save_ply. Browser-only: the scene arrives as a SceneFiles map, the trained splats leave as a
// PLY ArrayBuffer; CPU-heavy data work runs on a WorkerPool when one is given.
import { premultiplyU8, readBytes, resizeColmapImageU8 } from '../data/colmap.js';
import { decodeImage } from '../data/decode.js';
import { multiplyU8ToF32 } from '../data/opencv.js';
import { mapOrdered, defaultWorkersNumbers } from '../data/parallel.js';
import { TargetDataset, packTarget, srgb01ToU8 } from '../data/targets.js';
import { fitLensStrength } from '../data/lens_calibration.js';
import { writeGaussianPly, writeViewerPly } from '../data/ply.js';
import { Runtime, KernelLibrary } from '../runtime.js';
import { TrainingPipeline } from './pipeline.js';
import { attachDensification } from './attach.js';
import { TrainingLoop } from './train.js';
import { DensificationMode, resolveRunConfig } from './schedule.js';
import { loadSceneContext } from './scene.js';
import { loadScalarVolume, stbnTableForConfig, SOURCE_WHITE, SOURCE_NVIDIA } from './stbn.js';

const f32 = Math.fround;

/** trainer/config/validation.py ConfigError */
export class ConfigError extends Error { constructor(message) { super(message); this.name = 'ConfigError'; } }

/** trainer/config/validation.py validate_training_config */
export function validateTrainingConfig(args, { nCams, nTrain, nTest }) {
  const mode = args.densify_mode;
  if (!Object.values(DensificationMode).includes(mode)) throw new ConfigError(`'${mode}' is not a valid DensificationMode`);
  if (args.iters < 1 && !(args.preset === 'quality+' && args.iters === 0)) throw new ConfigError(`--iters must be >= 1, got ${args.iters}.`);
  if (args.max_splats < 1) throw new ConfigError(`--max-splats must be >= 1, got ${args.max_splats}.`);
  if (!(0.0 < args.final_splat_fraction && args.final_splat_fraction <= 1.0)) throw new ConfigError('--final-splat-fraction must be in (0, 1].');
  const maxPairs = 65_535 * 2_048;
  if (args.max_sort_pairs != null && !(1 <= args.max_sort_pairs && args.max_sort_pairs <= maxPairs)) throw new ConfigError(`--max-sort-pairs must be between 1 and ${maxPairs.toLocaleString('en-GB')}.`);
  if (args.densify_every < 1) throw new ConfigError(`--densify-every must be >= 1 (it divides the densify schedule); got ${args.densify_every}. Use --densify-mode none to disable densification.`);
  if (args.densify_from < 0) throw new ConfigError(`--densify-from must be >= 0, got ${args.densify_from}.`);
  if (args.densify_from > args.densify_to) throw new ConfigError(`--densify-from (${args.densify_from}) must be <= --densify-to (${args.densify_to}); otherwise the densify window never opens.`);
  if (+args.splat_profile_power < 1.0) throw new ConfigError(`--splat-profile-power must be >= 1, got ${args.splat_profile_power}: below 1 the falloff has a cusp at every splat's center.`);
  if (+args.prune_blend_weight < 0.0) throw new ConfigError(`--prune-blend-weight must be >= 0 (0 = off), got ${args.prune_blend_weight}.`);
  if (mode === DensificationMode.STRUCTURE_AWARE) {
    if (args.sad_structure_every < 1) throw new ConfigError(`--sad-structure-every must be >= 1 for --densify-mode structure_aware, got ${args.sad_structure_every}.`);
    if (args.sad_accum_every < 1) throw new ConfigError(`--sad-accum-every must be >= 1 for --densify-mode structure_aware, got ${args.sad_accum_every}.`);
    if (args.sad_max_split_factor < 1) throw new ConfigError(`--sad-max-split-factor must be >= 1, got ${args.sad_max_split_factor}.`);
  }
  const stbn = +args.stbn_pixel_fraction;
  if (stbn <= 0.0 || stbn > 1.0) throw new ConfigError(`--stbn-pixel-fraction must be in (0, 1], got ${stbn}. 1.0 = supervise every pixel (the feature off).`);
  if (stbn < 1.0) {
    if ((args.backward_pixel_stride | 0) > 1) throw new ConfigError(`--stbn-pixel-fraction ${stbn} and --backward-pixel-stride ${args.backward_pixel_stride} both subsample the backward's pixels; use one or the other.`);
  }
  const stride = Math.max(args.eval_holdout_stride, 1);
  if (nTrain < 1) throw new ConfigError(`empty training split: ${nCams} cameras with holdout stride ${stride} left 0 train views.`);
  if (args.eval_holdout && nTest < 1) throw new ConfigError(`--eval is on but the holdout split left 0 test views (${nCams} cameras, stride ${stride}).`);
}

// srgb01_to_u8(cv2.multiply(u8, 1/255)) gives back u8 for every byte (checked here once), so a target can be kept as its
// packed rgba8 bytes and its float32 sRGB pixels rebuilt exactly on demand.
const U8_ROUND_TRIP = (() => { const u = Uint8Array.from({ length: 256 }, (_, i) => i), b = srgb01ToU8(multiplyU8ToF32(u, 1 / 255)); return b.every((v, i) => v === i); })();

/** One TargetDataset target: the uint8 image load_colmap_image resized (cv2.resize output), held as TargetImages.pack bytes.
 * `data` is load_colmap_image's float32 sRGB result (cv2.multiply by 1/255), built on first use and kept until release(). */
export class HostTarget {
  /** @param {{width: number, height: number, channels: 3 | 4, data: Uint8Array}} resized */
  constructor({ width, height, channels, data }) {
    this.width = width; this.height = height; this.channels = channels; this._f32 = null;
    if (channels === 4) this.packed = data;
    else { const n = width * height, p = new Uint8Array(n * 4); for (let i = 0; i < n; i++) { p[4 * i] = data[3 * i]; p[4 * i + 1] = data[3 * i + 1]; p[4 * i + 2] = data[3 * i + 2]; p[4 * i + 3] = 255; } this.packed = p; }
    if (!U8_ROUND_TRIP) this.packed = packTarget(this, width, height);
  }
  get data() {
    if (!this._f32) {
      const p = this.packed, n = this.width * this.height;
      if (this.channels === 4) this._f32 = multiplyU8ToF32(p, 1 / 255);
      else { const rgb = new Uint8Array(n * 3); for (let i = 0; i < n; i++) { rgb[3 * i] = p[4 * i]; rgb[3 * i + 1] = p[4 * i + 1]; rgb[3 * i + 2] = p[4 * i + 2]; } this._f32 = multiplyU8ToF32(rgb, 1 / 255); }
    }
    return this._f32;
  }
  release() { this._f32 = null; }
}

/**
 * trainer/data/targets.py TargetDataset.__init__ for a scene: every image through load_colmap_image (decode, cvtColor,
 * exact resize), in image order. With a pool, decode and resize run in workers; an image with an alpha channel that alpha
 * training needs is decoded here through WebGPU (exact), as decodeImage requires.
 */
export async function loadTargetDataset(colmapScene, width, height, useAlpha, files, { pool = null, device = null, decode = null, log = () => {}, premultiply = false } = {}) {
  const t0 = performance.now();
  const pre = (decoded) => (premultiply ? premultiplyU8(decoded) : decoded);
  const local = async (path) => resizeColmapImageU8(pre(await (decode ?? decodeImage)(await readBytes(files, path), { loadAlpha: useAlpha, device })), width, height);
  const load = async (entry) => {
    const path = `${colmapScene.imageDir}/${entry.imageName}`;
    if (!files.has(path)) throw new Error(`FileNotFoundError: image not found: ${path}`);
    if (!pool || decode) return new HostTarget(await local(path));
    try { return new HostTarget(await pool.run('target', { path, source: files.get(path), width, height, loadAlpha: useAlpha, premultiply })); }
    catch (e) { if (/GPUDevice is required/.test(e.message)) return new HostTarget(await local(path)); throw e; }
  };
  const workers = pool && !decode ? pool.size : defaultWorkersNumbers(colmapScene.images.length);
  const srgb = [];
  for await (const image of mapOrdered(load, colmapScene.images, { workers })) srgb.push(image);
  log(`[data] loaded ${srgb.length} targets at ${width}x${height} in ${((performance.now() - t0) / 1000).toFixed(1)}s (${workers} decode ${pool && !decode ? 'workers' : 'threads'})`);
  return new TargetDataset(colmapScene, width, height, useAlpha, srgb);
}

/** NumPy's pairwise_sum for float32 (every addition rounded to float32), as np.mean reduces a contiguous float32 array. */
export function pairwiseSumF32(a, start = 0, n = a.length - start) {
  if (n < 8) { let res = 0; for (let i = 0; i < n; i++) res = f32(res + a[start + i]); return res; }
  if (n <= 128) {
    const r = [a[start], a[start + 1], a[start + 2], a[start + 3], a[start + 4], a[start + 5], a[start + 6], a[start + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] = f32(r[j] + a[start + i + j]);
    let res = f32(f32(f32(r[0] + r[1]) + f32(r[2] + r[3])) + f32(f32(r[4] + r[5]) + f32(r[6] + r[7])));
    for (; i < n; i++) res = f32(res + a[start + i]);
    return res;
  }
  let n2 = Math.floor(n / 2); n2 -= n2 % 8;
  return f32(pairwiseSumF32(a, start, n2) + pairwiseSumF32(a, start + n2, n - n2));
}

/** trainer/common/metrics.py psnr on np.clip(render[..., :3], 0, 1) (float32 RGBA) and target[..., :3] (float32). */
export function psnrImage(rgba, target, channels, pixels) {
  const sq = new Float32Array(pixels * 3);
  for (let p = 0, k = 0; p < pixels; p++) for (let c = 0; c < 3; c++, k++) {
    const r = Math.min(Math.max(rgba[p * 4 + c], 0), 1), d = f32(r - target[p * channels + c]);
    sq[k] = f32(d * d);
  }
  const mse = f32(f32(0 + pairwiseSumF32(sq)) / sq.length);
  return mse <= 1e-12 ? 99.0 : -10.0 * Math.log10(mse);
}

/** The pipeline's camera form ({view, proj: row-major 4x4 nested arrays, width, height}) of a dataset Camera. */
export function pipelineCamera(camera) {
  const rows = m => [0, 1, 2, 3].map(r => [m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]]);
  return { view: rows(camera.viewMatrix), proj: rows(camera.projMatrix), width: camera.imageSize[0], height: camera.imageSize[1] };
}

/** app.py TrainingApplication: prepare -> train -> evaluate -> export for one run. */
export class TrainingApplication {
  /**
   * @param {object} args schedule.js presetArgs (with cli.py's rule: lens_strength or natural_vignetting turns auto_lens off)
   * @param {{files: Map<string, Blob | ArrayBuffer | Uint8Array>, runtime?: Runtime | null, device?: GPUDevice | null,
   *   manifest?: object | null, manifestUrl?: string | URL | null, pool?: import('../data/workers.js').WorkerPool | null,
   *   decode?: Function | null, log?: (line: string) => void, onStage?: (stage: string, info: object) => void,
   *   signal?: AbortSignal | null, stbnVolume?: Blob | ArrayBuffer | Uint8Array | null}} o  stbnVolume: the bytes native reads
   *   from its .stbn cache (--stbn-source nvidia) or from --stbn-file (file): NVIDIA's STBN.zip or a .npy volume
   */
  constructor(args, { files, runtime = null, device = null, manifest = null, manifestUrl = null, pool = null, decode = null, log = () => {}, onStage = () => {}, signal = null, stbnVolume = null }) {
    Object.assign(this, { args, files, rt: runtime, device, manifest, manifestUrl, pool, decode, log, onStage, signal, stbnVolume });
    this.scene = null; this.targets = null; this.config = null; this.pipeline = null; this.loop = null; this.lib = null;
    this.timings = {}; this.lensFit = null;
  }

  _check() { if (this.signal?.aborted) throw this.signal.reason ?? new DOMException('Aborted', 'AbortError'); }
  _time(stage, seconds, extra = {}) { this.timings[stage] = +seconds.toFixed(3); this.onStage(stage, { seconds, ...extra }); }
  get structureAware() { return this.config.densify_mode === DensificationMode.STRUCTURE_AWARE; }
  camera(index) { return pipelineCamera(this.scene.colmapScene.images[index].camera); }

  /** app.py _prepare_scene: scene context, validation, RunConfig, targets, then the auto-lens fit when enabled. */
  async prepareScene() {
    const a = this.args;
    this.scene = await loadSceneContext(a, this.files, { pool: this.pool, decode: this.decode, log: this.log, onStage: (s, t) => this._time(s, t) });
    this._check();
    const sc = this.scene;
    validateTrainingConfig(a, { nCams: sc.cameraCount, nTrain: sc.trainIndices.length, nTest: sc.testIndices.length });
    this.config = resolveRunConfig(a, sc.extent);
    this._stbnVolumeCheck();
    let t = performance.now();
    // _prepare_target_dataset
    this.targets = await loadTargetDataset(sc.colmapScene, sc.width, sc.height, a.w_alpha > 0, this.files, { premultiply: a.w_alpha > 0 && !!a.alpha_premultiply, pool: this.pool, device: this.device ?? this.rt?.device ?? null, decode: this.decode, log: this.log });
    this._time('targets', (performance.now() - t) / 1000);
    this._check();
    if (a.auto_lens) {
      t = performance.now();
      const indices = new Map(sc.trainIndices.map(i => [sc.colmapScene.images[i].imageName, i]));
      const [strength, count] = await fitLensStrength(this.files, indices, this.targets.srgb);
      for (const i of sc.trainIndices) this.targets.srgb[i].release();
      a.lens_strength = strength; this.lensFit = { beta: strength, fit_contrasts: count };
      this.log('[auto-lens] ' + JSON.stringify({ beta: strength, fit_contrasts: count, total_wall_s: (performance.now() - t) / 1000 }));
      this._time('lens', (performance.now() - t) / 1000);
    }
  }

  /** The STBN volume a sparse run needs (stbn_table._require_scalar_path), checked before the targets load. */
  _stbnVolumeCheck() {
    const c = this.config.stbn;
    if (c.pixel_fraction >= 1.0 || c.source === SOURCE_WHITE || this.stbnVolume) return;
    throw new ConfigError(c.source === SOURCE_NVIDIA
      ? "NVIDIA scalar STBN asset not given. Pass NVIDIA's STBN.zip (https://github.com/NVIDIA-RTX/STBN, non-commercial licence) or the .npy that PERF-GS's scripts/data/download_stbn.py writes, or use --stbn-source white."
      : '--stbn-source file requires the volume (a .npy).');
  }

  /** app.py _create_device + _create_pipeline_for_scene: kernels, TrainingPipeline with the COLMAP (plus stereo) initial
   * state, the lens strength on the rasteriser, mip_filter.set_cameras on the training views (attachDensification). */
  async createPipeline() {
    const t = performance.now(), a = this.args, sc = this.scene, cfg = this.config;
    this.rt ??= await Runtime.create(this.device ? { device: this.device } : {});
    this.lib = this.manifest ? new KernelLibrary(this.rt, this.manifest) : await KernelLibrary.fetch(this.rt, this.manifestUrl);
    await this.lib.build();
    this._check();
    // pipeline.py: StbnMask.for_config. The volume is what native reads from its .stbn cache or --stbn-file.
    let stbn = null;
    if (cfg.stbn.pixel_fraction < 1.0) {
      this._stbnVolumeCheck();
      stbn = stbnTableForConfig(cfg.stbn, cfg.stbn.source === SOURCE_WHITE ? null : await loadScalarVolume(this.stbnVolume));
      this.log(stbn.line);
    }
    // _plan_memory: the VRAM budget is unknown in a browser, so capacity is --max-splats unchecked (PERF-GS's own branch).
    const pipe = this.pipeline = new TrainingPipeline(this.rt, this.lib, { width: sc.width, height: sc.height, maxSplats: a.max_splats, config: cfg,
      stbn, ...(a.max_sort_pairs != null ? { maxSortPairs: a.max_sort_pairs } : {}) });
    attachDensification(pipe, { config: cfg, args: a, cameras: sc.trainIndices.map(i => this.camera(i)), width: sc.width, height: sc.height });
    const p = sc.colmapScene.initialPoints;
    pipe.loadSnapshot({ means: p.means, logScales: p.log_scales, rotQuats: p.rot_quats, opacities: p.opacities, colorLogits: p.color_logits });
    const strength = a.lens_strength ?? null;
    pipe.rasterizer.naturalVignetting = strength === null ? Number(a.natural_vignetting) : strength;
    this._time('pipeline', (performance.now() - t) / 1000);
  }

  /** app.py _prepare_textures + _structure_fields: training targets go to the GPU per step (TargetImages.select, the
   * streamed residency), and each training view's structure-tensor field is built once on the GPU. */
  async prepareTextures() {
    if (!this.structureAware) return;
    const t = performance.now(), sc = this.scene;
    await this.pipeline.structureFields.prepare(sc.trainIndices, async i => this.targets.srgb[i].packed);
    this._time('structure', (performance.now() - t) / 1000);
  }

  /** app.py _create_training_services + build_training_loop (schedules and the densifier live in TrainingLoop). */
  buildTrainingLoop(onProgress = null) {
    const sc = this.scene, pipe = this.pipeline;
    this.loop = new TrainingLoop({ pipeline: pipe, args: this.args, config: this.config, onProgress, log: this.log, scene: {
      cameras: sc.colmapScene.images.map(e => pipelineCamera(e.camera)), trainIndices: sc.trainIndices, testIndices: sc.testIndices,
      extent: sc.extent, mortonMin: sc.mortonMin, mortonMax: sc.mortonMax, initialCount: sc.initialGaussianCount, width: sc.width, height: sc.height,
      targets: async i => this.targets.srgb[i].packed, structureTextures: this.structureAware ? pipe.structureFields.lookup : null } });
    return this.loop;
  }

  /** app.py prepare_run */
  async prepareRun(onProgress = null) {
    await this.prepareScene(); this._check();
    await this.createPipeline(); this._check();
    await this.prepareTextures(); this._check();
    return this.buildTrainingLoop(onProgress);
  }

  /** app.py launch_training_loop */
  async train(o = {}) {
    const stop = () => this.loop.stop();
    this.signal?.addEventListener('abort', stop);
    // _check_convergence (quality+, iters 0): eval_test_psnr_srgb on the monitor's training cameras decides the plateau.
    const evaluate = o.evaluate ?? (async cameras => {
      const { psnr } = await this.evaluateTestPsnr({ indices: cameras, timed: false }), m = this.loop.convergence;
      this.log(`[quality+] step ${this.loop.trainingStep.toLocaleString('en-US')}, train probe ${psnr.toFixed(3)} dB, ${psnr >= m.reference + 0.05 ? 0 : m.staleChecks + 1}/3 checks below the improvement threshold`);
      return psnr;
    });
    try { const r = await this.loop.run({ ...o, evaluate }); this._time('train', r.seconds, { steps: r.steps }); return r; }
    finally { this.signal?.removeEventListener('abort', stop); }
  }

  /** evaluation.py eval_test_psnr_srgb: render each held-out view with the last training step's SH degree and hardness,
   * PSNR against its float32 sRGB target; the mean of the per-view dB (the paper metric) and the splat count. */
  async evaluateTestPsnr({ indices = this.scene.testIndices, onView = null, timed = true } = {}) {
    const t = performance.now(), pipe = this.pipeline, n = await pipe.activeCount(), perView = [];
    for (const i of indices) {
      this._check();
      const img = await pipe.render(this.camera(i)), target = this.targets.srgb[i];
      perView.push({ camera: i, psnr: psnrImage(img, target.data, target.channels, this.scene.width * this.scene.height) });
      target.release();
      onView?.(perView.length, indices.length);
    }
    const psnr = perView.length ? perView.reduce((s, v) => s + v.psnr, 0) / perView.length : 0.0;
    if (timed) this._time('evaluate', (performance.now() - t) / 1000);
    return { psnr, count: n, perView };
  }

  /** export.py save_ply: the live splats as a 3DGS .ply (write_gaussian_ply with the Mip kernel and active SH degree
   * comment when the Mip filter is on, and the lens strength comment). */
  async savePly() { return (await this.savePlys({ viewer: false })).training; }

  /** One readback, two files: PERF-GS's training PLY and the same splats baked for standard viewers (writeViewerPly). */
  async savePlys({ viewer = true } = {}) {
    const pipe = this.pipeline, g = await pipe.readGaussians();
    if (g.count === 0) throw new Error('ValueError: pipeline has 0 gaussians; nothing to save');
    const raster = this.config.raster;
    const splats = { mean: g.means, sh0: g.colorLogits, opacity: g.opacityLogits, log_scale: g.logScales, rot_quat: g.rotQuats };
    const opts = { features_rest: pipe.buffers.sh ? g.featuresRest : null, filter_3d: raster.mip_enabled ? g.filter3d : null,
      mip_kernel_size: raster.kernel_size, active_sh_degree: pipe.activeShDegree, natural_vignetting: pipe.rasterizer.naturalVignetting };
    return { training: writeGaussianPly(splats, opts), viewer: viewer ? writeViewerPly(splats, opts) : null };
  }
}
