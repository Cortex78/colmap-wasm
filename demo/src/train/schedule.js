// PERF-GS WebGPU port: run configuration, schedules and camera sampling. Pure host logic, no GPU.
// trainer/frontend/settings.py (presets), trainer/config/resolve.py (RunConfig), trainer/frontend/schedule.py,
// trainer/frontend/sampling.py. Python's random.Random is reproduced bit for bit so that "sadgs" sampling visits
// the cameras in the same order as PERF-GS for the same seed.

export const QUALITY_STEPS = 3500;
export const DensificationMode = { NONE: 'none', SIMPLE: 'simple', STRUCTURE_AWARE: 'structure_aware' };

/** CLI defaults as PERF-GS resolves them (settings.py SETTINGS plus cli.py), Truck balanced run as reference. */
export const DEFAULT_ARGS = Object.freeze({
  preset: 'balanced', iters: 3000, lr_recipe: 'short', densify_mode: 'structure_aware', grad_thresh: 0.00058,
  densify_from: 100, densify_to: 1900, densify_every: 100, reset_every: 1200, max_splats: 2_600_000,
  final_splat_fraction: 1.0, lambda_ssim: 0.3, log_every: 0, ppisp: false, sh_degree: 2, sh_band_interval: 0,
  mip_splatting: true, mip_kernel_size: 0.1, extinction_hardness: 1.0, extinction_hardness_warmup: 500,
  backward_pixel_stride: 1, stbn_pixel_fraction: 1.0, stbn_warmup_iters: 0, stbn_max_fraction: 0.0, stbn_source: 'nvidia',
  stbn_file: '', stbn_seed: 0, stbn_independent: false, stbn_select_mode: 'global', image_residency: 'stream',
  adam_moments: 'bf16', prune_blend_weight: 0.2, prune_blend_from: 900, splat_kernel: 'gaussian', splat_profile_power: 1.0,
  splat_profile_onset: 0.0, evaluation: false, stream_every: 10, position_lr_max_steps: 0, downsample: 2,
  preview_every: 0, render_all_every: 0, eval_every: 0, eval_iters: null, eval_holdout: 1, eval_holdout_stride: 8,
  psnr_curve: false, psnr_curve_every: 0, n_scoring_views: 10, t_opacity: 0.005, t_big_scale: 0.1, prune_scale3d: 1.0,
  opacity_reg: 0.0, scale_reg: 0.0, w_alpha: 0.0, alpha_premultiply: false, max_sort_pairs: null, z_near_cull: 0.01, morton_every: 0, cluster_cull: true,
  sad_tau_split: 0.64, sad_tau_prune: 0.8, sad_grad_threshold: 1e-5, sad_accum_every: 10, sad_structure_every: 500,
  sad_freq_grad_threshold: 2e-5, sad_split_power: 0.5, sad_max_split_factor: 2, sad_ks_scale_power: 1.0,
  sad_structure_min_opacity: 0.1, sad_opacity_cap: 0.8, sad_relative_reset: true, sad_reset_decay: 0.1, densify_diag: false,
  sad_match_loss_lrs: 1, sad_lambda_l2: 6.0, lambda_l2: 0.0, seed: 42, sample_mode: 'sadgs', stereo_init: true, auto_lens: true,
  natural_vignetting: false, init_opacity: 0.1, grow_scale3d: 0.001, opacity_reset_value: 0.01, flat_bucket_backward: true,
});

/** settings.py PRESETS and preset_values */
export const PRESETS = {
  ultrafast: { max_splats: 1_850_000, sh_band_interval: 500, stbn_pixel_fraction: 0.25, image_residency: 'gpu', densify_to: 1600,
    grad_thresh: 0.00060, prune_blend_from: 650, prune_blend_weight: 0.25 },
  balanced: {},
  quality: { max_splats: 4_000_000, sh_degree: 3, iters: QUALITY_STEPS, final_splat_fraction: 0.75 },
};
PRESETS['quality+'] = { ...PRESETS.quality, iters: 0 };
export function presetArgs(name, overrides = {}) {
  const touched = new Set(['lr_recipe', 'adam_moments', 'lambda_ssim', 'densify_from', 'prune_blend_weight', 'splat_kernel',
    'splat_profile_power', 'splat_profile_onset', ...Object.values(PRESETS).flatMap(Object.keys)]);
  const base = { ...DEFAULT_ARGS };
  for (const k of touched) base[k] = DEFAULT_ARGS[k];
  return { ...base, ...PRESETS[name], preset: name, ...overrides };
}

/** resolve.py shader_specialization: compile-time defines of the kernel manifest a run needs. */
export function shaderSpecialization(args) {
  const fraction = +args.stbn_pixel_fraction, enabled = fraction < 1.0;
  const staged = +args.stbn_warmup_iters > 0 ? 0 : +(args.stbn_max_fraction || 0);
  return { backward_pixel_stride: args.backward_pixel_stride, hardness_is_one: +args.extinction_hardness <= 1.0,
    stbn_enabled: enabled, stbn_staged_fraction: enabled && staged ? Math.max(staged, fraction) : 0,
    adam_bf16: args.adam_moments === 'bf16', splat_kernel: args.splat_kernel, splat_profile_power: +args.splat_profile_power,
    splat_profile_onset: +args.splat_profile_onset };
}

/** resolve.py RunConfig.from_args */
export function resolveRunConfig(args, sceneExtent) {
  const mode = args.densify_mode, sad = mode === DensificationMode.STRUCTURE_AWARE && args.sad_match_loss_lrs;
  const loss = { alpha_weight: args.w_alpha, ssim_weight: args.lambda_ssim, l2_weight: sad ? args.sad_lambda_l2 : args.lambda_l2 };
  let base = sad ? { mean: 1.6e-4, scale: 0.01, rot: 0.002, opacity: 0.05, color: 0.0025, sh_rest: 0.015 / 20 }
    : { mean: 1.6e-4, scale: 5e-3, rot: 1e-3, opacity: 2.5e-2, color: 2.5e-3, sh_rest: 0.015 / 20 };
  let decay = [1, 1];
  if (args.lr_recipe === 'quality') { base = { ...base, opacity: base.opacity * 0.7 }; decay = [3.0, 0.5]; }
  const untilConvergence = args.preset === 'quality+';
  const schedule = { iterations: args.iters, densify_from: args.densify_from, densify_to: args.densify_to, densify_every: args.densify_every,
    reset_every: args.reset_every, densify_mode: mode, sad_structure_every: args.sad_structure_every, sad_accum_every: args.sad_accum_every,
    preview_every: args.preview_every ?? args.iters, log_every: args.log_every, render_all_every: args.render_all_every,
    eval_every: args.evaluation ? (args.eval_every ?? args.iters) : 0, psnr_curve_enabled: !!args.psnr_curve, psnr_curve_every: args.psnr_curve_every,
    morton_every: args.morton_every, stream_every: args.stream_every, mip_enabled: !!args.mip_splatting,
    eval_iters: args.evaluation ? [...new Set(args.eval_iters || [])].sort((a, b) => a - b) : [],
    prune_blend_weight: +args.prune_blend_weight, prune_blend_from: +args.prune_blend_from, render_all_on_preview: !!args.evaluation,
    until_convergence: untilConvergence };
  schedule.optimization_steps = untilConvergence ? QUALITY_STEPS : schedule.iterations;
  schedule.blend_prune_start = schedule.prune_blend_from || schedule.densify_to;
  const bandInterval = args.sh_band_interval > 0 ? args.sh_band_interval
    : args.sh_degree <= 0 ? Math.max(1, schedule.optimization_steps) : Math.max(1, Math.floor(schedule.optimization_steps / (2 * args.sh_degree)));
  return {
    densify_mode: mode, schedule,
    raster: { z_near_cull: args.z_near_cull, cluster_cull: args.cluster_cull, mip_enabled: args.mip_splatting,
      kernel_size: args.mip_splatting ? args.mip_kernel_size : 0.3 },
    loss, regularization: { opacity_weight: args.opacity_reg, scale_weight: args.scale_reg },
    appearance: { sh_degree: args.sh_degree, band_interval: bandInterval },
    stbn: { pixel_fraction: +args.stbn_pixel_fraction, warmup_iters: +args.stbn_warmup_iters, backward_compacted: +args.stbn_pixel_fraction < 1,
      source: args.stbn_source, file_path: args.stbn_file, seed: +args.stbn_seed, independent: !!args.stbn_independent, select_mode: args.stbn_select_mode },
    densify: { t_opacity: args.t_opacity, t_big_scale: args.t_big_scale * sceneExtent, t_opacity_reset_value: args.opacity_reset_value,
      reset_relative: args.sad_relative_reset, reset_decay: args.sad_reset_decay },
    structure: { n_scoring_views: args.n_scoring_views, tau_split: args.sad_tau_split, tau_prune: args.sad_tau_prune,
      grad_threshold: args.sad_grad_threshold, split_power: args.sad_split_power, max_split_factor: args.sad_max_split_factor,
      ks_scale_power: args.sad_ks_scale_power, t_opacity: args.sad_structure_min_opacity, opacity_cap: args.sad_opacity_cap,
      dense_scale: args.grow_scale3d * sceneExtent, rank_split_families: args.preset === 'quality' || args.preset === 'quality+',
      detailed_diagnostics: !!args.densify_diag },
    base_lrs: base,
    position_lr_max_steps: args.position_lr_max_steps <= 0 ? schedule.optimization_steps : args.position_lr_max_steps,
    scale_rotation_lr_decay: decay, ppisp: !!args.ppisp, specialization: shaderSpecialization(args),
  };
}

/** schedule.py TrainingSchedule */
export class TrainingSchedule {
  constructor(cfg) { this.config = cfg; }
  eventsAt(it) {
    const c = this.config;
    let densify = c.densify_mode !== DensificationMode.NONE && c.densify_from < it && it <= c.densify_to && (it - c.densify_from) % c.densify_every === 0;
    const opacity_reset = c.reset_every > 0 && it % c.reset_every === 0 && c.densify_from <= it && it <= c.densify_to;
    if (densify && opacity_reset) densify = false;
    const structure = c.densify_mode === DensificationMode.STRUCTURE_AWARE && densify && it % c.sad_structure_every === 0;
    let preview = false;
    if (c.preview_every > 0) preview = it === c.iterations || [it - 50, it - 350].some(tick => tick > 0 && tick % c.preview_every === 0
      && (!c.iterations || tick < c.iterations) && it - tick === (c.reset_every > 0 && tick % c.reset_every === 0 ? 350 : 50));
    const render_all = c.render_all_every > 0 ? (it % c.render_all_every === 0 || it === c.iterations) : preview && c.render_all_on_preview;
    const log = c.log_every > 0 && (it % c.log_every === 0 || it === 1 || it === c.iterations);
    const evalNow = (c.eval_every > 0 && it % c.eval_every === 0) || c.eval_iters.includes(it);
    const psnr_curve = c.psnr_curve_enabled && (it + 1) % Math.max(1, c.psnr_curve_every) === 0;
    const morton = c.morton_every > 0 && it % c.morton_every === 0 && !densify;
    const mip_after_densify = c.mip_enabled && densify;
    const mip_periodic = c.mip_enabled && it > c.densify_to && it % 100 === 0
      && (it < c.optimization_steps - 100 || (c.until_convergence && it > c.optimization_steps));
    const blend_prune = densify && c.prune_blend_weight > 0 && it >= c.blend_prune_start && !this.resetInWindow(it);
    return { iteration: it, densify, opacity_reset, structure, preview, render_all, log, eval: evalNow, psnr_curve, morton,
      mip_after_densify, mip_periodic, blend_prune };
  }
  resetInWindow(it) {
    const c = this.config; if (c.reset_every <= 0) return false;
    const last = Math.floor((it - 1) / c.reset_every) * c.reset_every;
    return last > 0 && last >= it - c.densify_every && c.densify_from <= last && last <= c.densify_to;
  }
}

const logLerp = (start, end, step, steps) => { const t = Math.min(Math.max(step / Math.max(steps, 1), 0), 1); return Math.exp(Math.log(start) * (1 - t) + Math.log(end) * t); };

/** schedule.py LearningRateSchedule */
export class LearningRateSchedule {
  constructor({ base, extent, meanSteps, iterations, scaleRotationDecay }) {
    Object.assign(this, { base, meanSteps, iterations, decay: scaleRotationDecay });
    this.meanInit = base.mean * extent; this.meanFinal = base.mean * 1e-2 * extent;
  }
  at(step) {
    const f = logLerp(this.decay[0], this.decay[1], step, this.iterations);
    return { ...this.base, mean: logLerp(this.meanInit, this.meanFinal, step, this.meanSteps), scale: this.base.scale * f, rot: this.base.rot * f };
  }
  shortObjective(step, r, loss) {
    step = Math.min(step, this.iterations);
    const progress = (step - 1) / this.iterations, phase = Math.max(0, (step / this.iterations - 0.73) / (1 - 0.73));
    const w = 0.5 - 0.5 * Math.cos(Math.PI * phase), geometry = 0.08 ** w, appearance = 0.6 ** w, cd = 0.3 ** progress;
    return [{ ...r, mean: 2 * r.mean * geometry, scale: r.scale * geometry, rot: r.rot * 3 * (1 / 6) ** progress * geometry,
      opacity: r.opacity * 0.7 * cd * appearance, color: r.color * cd * appearance, sh_rest: r.sh_rest * cd * appearance },
      { ...loss, l2_weight: loss.l2_weight * (1 + 1.5 * w) }];
  }
}

/** schedule.py ExtinctionHardnessSchedule */
export class ExtinctionHardnessSchedule {
  constructor(target, warmup) { this.target = +target; this.warmup = warmup | 0; this.firstDensify = null; }
  notifyFirstDensification(it) { if (this.firstDensify === null) this.firstDensify = it; }
  at(step) {
    if (this.target <= 1 || this.warmup < 0) return this.target;
    if (this.firstDensify === null || step <= this.firstDensify) return 1;
    if (this.warmup === 0) return this.target;
    return Math.exp(Math.log(this.target) * Math.min((step - this.firstDensify) / this.warmup, 1));
  }
}

export class AppearanceSchedule {
  constructor(cfg) { this.cfg = cfg; }
  at(step) { return this.cfg.sh_degree <= 0 ? 0 : Math.min(this.cfg.sh_degree, Math.floor(step / this.cfg.band_interval)); }
}

/** schedule.py ConvergenceMonitor (quality+) */
export class ConvergenceMonitor {
  constructor(trainIndices, readyStep) {
    const n = trainIndices.length, k = Math.min(8, n);
    this.cameras = Array.from({ length: k }, (_, i) => trainIndices[Math.floor(k > 1 ? i * (n - 1) / (k - 1) : 0)]);
    this.interval = Math.max(100, 4 * n); this.first = Math.max(readyStep, 1); this.reference = -Infinity; this.staleChecks = 0;
  }
  due(step) { return step >= this.first && (step - this.first) % this.interval === 0; }
  observe(psnr) {
    if (!Number.isFinite(psnr)) throw new Error('Training-view convergence score is nonfinite.');
    if (psnr >= this.reference + 0.05) { this.reference = psnr; this.staleChecks = 0; } else this.staleChecks++;
    return this.staleChecks >= 3;
  }
}

/** CPython's random.Random: MT19937 seeded by init_by_array over the seed's 32-bit words; shuffle via _randbelow. */
export class PyRandom {
  constructor(seed) {
    this.mt = new Uint32Array(624); this.i = 625;
    let s = BigInt(Math.abs(seed)); const key = [];
    do { key.push(Number(s & 0xffffffffn)); s >>= 32n; } while (s > 0n);
    this.initByArray(key);
  }
  initGenrand(s) {
    const mt = this.mt; mt[0] = s >>> 0;
    for (let i = 1; i < 624; i++) { const p = mt[i - 1] ^ (mt[i - 1] >>> 30); mt[i] = (Math.imul(1812433253, p) + i) >>> 0; }
    this.i = 624;
  }
  initByArray(key) {
    this.initGenrand(19650218); const mt = this.mt, n = 624, len = key.length;
    let i = 1, j = 0;
    for (let k = Math.max(n, len); k; k--) {
      const p = mt[i - 1] ^ (mt[i - 1] >>> 30); mt[i] = ((mt[i] ^ Math.imul(p, 1664525)) + key[j] + j) >>> 0;
      i++; j++; if (i >= n) { mt[0] = mt[n - 1]; i = 1; } if (j >= len) j = 0;
    }
    for (let k = n - 1; k; k--) {
      const p = mt[i - 1] ^ (mt[i - 1] >>> 30); mt[i] = ((mt[i] ^ Math.imul(p, 1566083941)) - i) >>> 0;
      i++; if (i >= n) { mt[0] = mt[n - 1]; i = 1; }
    }
    mt[0] = 0x80000000;
  }
  uint32() {
    const mt = this.mt;
    if (this.i >= 624) {
      for (let k = 0; k < 624; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff);
        mt[k] = mt[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.i = 0;
    }
    let y = mt[this.i++];
    y ^= y >>> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >>> 18;
    return y >>> 0;
  }
  getrandbits(k) { if (k > 32) throw new Error('getrandbits > 32 not needed here'); return this.uint32() >>> (32 - k); }
  randbelow(n) { const k = 32 - Math.clz32(n); let r = this.getrandbits(k); while (r >= n) r = this.getrandbits(k); return r; }
  shuffle(x) { for (let i = x.length - 1; i > 0; i--) { const j = this.randbelow(i + 1); [x[i], x[j]] = [x[j], x[i]]; } return x; }
}

/** sampling.py CameraSampler. Only "sadgs" is reproduced exactly; "uniform" draws from a seeded PyRandom. */
export class CameraSampler {
  constructor(mode, trainIndices, testIndices, seed) {
    this.mode = mode; this.train = [...trainIndices]; this.py = new PyRandom(seed);
    if (mode === 'sadgs') {
      const train = [...trainIndices], test = [...testIndices];
      this.py.shuffle(train); this.py.shuffle(test);
      this.base = train; this.stack = [...train];
    }
  }
  next() {
    if (this.mode === 'sadgs') {
      if (!this.stack.length) { this.stack.push(...this.base); this.py.shuffle(this.stack); }
      return this.stack.shift();
    }
    return this.train[this.py.randbelow(this.train.length)];
  }
}

/** frontend/evaluation holdout_split: every stride-th camera (index % stride == 0) is held out. */
export function holdoutSplit(cameraCount, stride, enabled) {
  const all = [...Array(cameraCount).keys()];
  if (!enabled) return { test: all, train: all };
  return { test: all.filter(i => i % stride === 0), train: all.filter(i => i % stride !== 0) };
}
