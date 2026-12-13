// trainer/data/colmap.py (PERF-GS 87f287f): COLMAP sparse-model parsers, camera matrices, initial points, scene extent and
// load_colmap_image. A scene is a SceneFiles map: relative POSIX path (from the scene directory) -> Blob | ArrayBuffer | Uint8Array.
import { Camera } from './dataset.js';
import { f32, comparePyStr, pyFloat, pyInt, pyStrip, pySplit, pySplitLines, pySuffix } from './pycompat.js';
import { knnDistances } from './knn.js';
import { resizeArea, resizeLinear, multiplyU8ToF32 } from './opencv.js';
import { decodeImage, imageSizeFromHeader } from './decode.js';

export const SH_C0 = 0.28209479177387814;

/** trainer/data/colmap.py ColmapImageEntry (image id starts at 1) */
export class ColmapImageEntry {
  constructor(imageId, imageName, camera) { this.imageId = imageId; this.imageName = imageName; this.camera = camera; }
}

/** trainer/data/colmap.py ColmapDataset */
export class ColmapDataset {
  constructor({ images, imageDir, initialPoints, sceneExtent = 1.0, downsample = 1 }) {
    this.images = images; this.imageDir = imageDir; this.initialPoints = initialPoints;
    this.sceneExtent = sceneExtent; this.downsample = downsample;
  }
}

/** Bytes of one scene file. */
export async function readBytes(files, path) {
  const v = files.get(path);
  if (v === undefined) throw new Error(`FileNotFoundError: ${path}`);
  if (v instanceof ArrayBuffer) return new Uint8Array(v);
  if (ArrayBuffer.isView(v)) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  return new Uint8Array(await v.arrayBuffer());
}
const isDir = (files, dir) => { const p = `${dir}/`; for (const k of files.keys()) if (k.startsWith(p)) return true; return false; };
const exists = (files, path) => files.has(path) || isDir(files, path);
const utf8 = (bytes) => new TextDecoder('utf-8', { fatal: true }).decode(bytes);
const view = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
const u64 = (dv, o) => Number(dv.getBigUint64(o, true));

/** trainer/data/colmap.py _quat_wxyz_to_rotmat: row-major float64 3x3. */
export function quatWxyzToRotmat(qw, qx, qy, qz) {
  const n = Math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  const w = qw / n, x = qx / n, y = qy / n, z = qz / n;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

/** trainer/data/colmap.py _parse_cameras (cameras.txt) -> Map camera_id -> {model, width, height, fx, fy, cx, cy} */
export function parseCameras(bytes) {
  const cameras = new Map();
  for (const raw of pySplitLines(utf8(bytes))) {
    const line = pyStrip(raw);
    if (!line || line.startsWith('#')) continue;
    const parts = pySplit(line);
    const camId = pyInt(parts[0]), model = parts[1], width = pyInt(parts[2]), height = pyInt(parts[3]);
    const params = parts.slice(4).map(pyFloat);
    let fx, fy, cx, cy;
    if (model === 'SIMPLE_PINHOLE') {
      if (params.length !== 3) throw new Error(`ValueError: expected 3 values to unpack, got ${params.length}`);
      [fx, cx, cy] = params; fy = fx;
    } else if (model === 'PINHOLE') {
      if (params.length !== 4) throw new Error(`ValueError: expected 4 values to unpack, got ${params.length}`);
      [fx, fy, cx, cy] = params;
    } else throw new Error(`ValueError: unsupported COLMAP camera model ${model}`);
    cameras.set(camId, { model, width, height, fx, fy, cx, cy });
  }
  return cameras;
}

/** trainer/data/colmap.py _parse_images (images.txt; metadata on every other non-empty, non-comment line). */
export function parseImages(bytes) {
  const lines = pySplitLines(utf8(bytes)).filter((ln) => pyStrip(ln) && !ln.startsWith('#')).map(pyStrip);
  const entries = [];
  for (let i = 0; i < lines.length; i += 2) {
    const p = pySplit(lines[i]);
    entries.push({
      image_id: pyInt(p[0]), qw: pyFloat(p[1]), qx: pyFloat(p[2]), qy: pyFloat(p[3]), qz: pyFloat(p[4]),
      tx: pyFloat(p[5]), ty: pyFloat(p[6]), tz: pyFloat(p[7]), camera_id: pyInt(p[8]), name: p[9],
    });
  }
  return entries;
}

/** trainer/data/colmap.py _parse_points3d (points3D.txt) -> {positions: Float32Array n*3, colors: Float32Array n*3} */
export function parsePoints3d(bytes) {
  const pts = [], cols = [];
  for (const raw of pySplitLines(utf8(bytes))) {
    const line = pyStrip(raw);
    if (!line || line.startsWith('#')) continue;
    const p = pySplit(line);
    pts.push(pyFloat(p[1]), pyFloat(p[2]), pyFloat(p[3]));
    cols.push(pyInt(p[4]) / 255.0, pyInt(p[5]) / 255.0, pyInt(p[6]) / 255.0);
  }
  return { positions: Float32Array.from(pts), colors: Float32Array.from(cols) };
}

/** trainer/data/colmap.py _view_matrix */
export function viewMatrix(qw, qx, qy, qz, tx, ty, tz) {
  const R = quatWxyzToRotmat(qw, qx, qy, qz);
  const M = new Float32Array(16);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[r * 4 + c] = R[r * 3 + c];
  M[3] = tx; M[7] = ty; M[11] = tz; M[15] = 1;
  return M;
}

/** trainer/data/colmap.py _projection_matrix */
export function projectionMatrix(fx, fy, cx, cy, width, height, zNear = 0.01, zFar = 100.0) {
  const M = new Float32Array(16);
  M[0] = 2.0 * fx / width;
  M[5] = 2.0 * fy / height;
  M[2] = 2.0 * cx / width - 1.0;
  M[6] = 2.0 * cy / height - 1.0;
  M[10] = zFar / (zFar - zNear);
  M[11] = -zFar * zNear / (zFar - zNear);
  M[14] = 1.0;
  return M;
}

/** trainer/data/colmap.py _srgb_colors_to_sh0: float32 (srgb - 0.5) / SH_C0, with SH_C0 rounded to float32 (NumPy 2 weak scalars). */
export function srgbColorsToSh0(srgb) {
  const c0 = f32(SH_C0), out = new Float32Array(srgb.length);
  for (let i = 0; i < srgb.length; i++) out[i] = f32(srgb[i] - 0.5) / c0;
  return out;
}

/** trainer/data/colmap.py _find_sparse_dir -> [dir | null, 'text' | 'bin' | ''] */
export function findSparseDir(files) {
  if (files.has('sparse/0/text/cameras.txt')) return ['sparse/0/text', 'text'];
  if (files.has('sparse/0/cameras.txt')) return ['sparse/0', 'text'];
  if (files.has('sparse/0/cameras.bin')) return ['sparse/0', 'bin'];
  return [null, ''];
}

/** trainer/data/colmap.py _parse_cameras_bin (SIMPLE_PINHOLE and PINHOLE kept; other models skipped with PERF-GS's own
 * parameter-count table {2: 4, 3: 5, 4: 5, 5: 12}, default 4). */
export function parseCamerasBin(bytes) {
  const dv = view(bytes), cameras = new Map();
  const num = u64(dv, 0);
  let o = 8;
  for (let i = 0; i < num; i++) {
    const camId = dv.getInt32(o, true), modelId = dv.getUint32(o + 4, true), w = u64(dv, o + 8), h = u64(dv, o + 16);
    o += 24;
    let fx, fy, cx, cy, model;
    if (modelId === 0) {
      fx = fy = dv.getFloat64(o, true); cx = dv.getFloat64(o + 8, true); cy = dv.getFloat64(o + 16, true); o += 24; model = 'SIMPLE_PINHOLE';
    } else if (modelId === 1) {
      fx = dv.getFloat64(o, true); fy = dv.getFloat64(o + 8, true); cx = dv.getFloat64(o + 16, true); cy = dv.getFloat64(o + 24, true); o += 32; model = 'PINHOLE';
    } else {
      o += ({ 2: 4, 3: 5, 4: 5, 5: 12 }[modelId] ?? 4) * 8;
      continue;
    }
    cameras.set(camId, { model, width: w, height: h, fx, fy, cx, cy });
  }
  return cameras;
}

/** trainer/data/colmap.py _parse_images_bin. Images named in `trackNames` also get `tracks`: {xy: Float64Array, ids: Float64Array}
 * of their registered observations (point3D id >= 0), in file order. */
export function parseImagesBin(bytes, trackNames = null) {
  const dv = view(bytes), entries = [];
  const num = u64(dv, 0);
  let o = 8;
  for (let i = 0; i < num; i++) {
    const e = { image_id: dv.getInt32(o, true) };
    e.qw = dv.getFloat64(o + 4, true); e.qx = dv.getFloat64(o + 12, true); e.qy = dv.getFloat64(o + 20, true); e.qz = dv.getFloat64(o + 28, true);
    e.tx = dv.getFloat64(o + 36, true); e.ty = dv.getFloat64(o + 44, true); e.tz = dv.getFloat64(o + 52, true);
    e.camera_id = dv.getInt32(o + 60, true);
    o += 64;
    let end = o;
    while (bytes[end] !== 0) { if (end >= bytes.length) throw new Error('truncated images.bin'); end++; }
    e.name = utf8(bytes.subarray(o, end));
    o = end + 1;
    const np = u64(dv, o);
    o += 8;
    if (trackNames !== null && trackNames.has(e.name)) {
      const xy = [], ids = [];
      for (let k = 0; k < np; k++) {
        const id = dv.getBigInt64(o + 24 * k + 16, true);
        if (id >= 0n) { xy.push(dv.getFloat64(o + 24 * k, true), dv.getFloat64(o + 24 * k + 8, true)); ids.push(Number(id)); }
      }
      e.tracks = { xy: Float64Array.from(xy), ids: Float64Array.from(ids) };
    }
    o += np * 24;
    entries.push(e);
  }
  return entries;
}

/** trainer/data/colmap.py _parse_points3d_bin -> {positions: Float32Array n*3, colors: Float32Array n*3} */
export function parsePoints3dBin(bytes) {
  const dv = view(bytes);
  const num = u64(dv, 0);
  const positions = new Float32Array(num * 3), colors = new Float32Array(num * 3);
  let o = 8;
  for (let i = 0; i < num; i++) {
    positions[3 * i] = dv.getFloat64(o + 8, true); positions[3 * i + 1] = dv.getFloat64(o + 16, true); positions[3 * i + 2] = dv.getFloat64(o + 24, true);
    colors[3 * i] = bytes[o + 32] / 255.0; colors[3 * i + 1] = bytes[o + 33] / 255.0; colors[3 * i + 2] = bytes[o + 34] / 255.0;
    const trackLength = u64(dv, o + 43);
    o += 51 + trackLength * 8;
  }
  return { positions, colors };
}

/** The k-NN scale initialisation of load_colmap: k = 3 neighbours (cKDTree query k + 1, column 0 is self), mean squared
 * distance in float64, cast to float32, clipped below at 1e-7, sqrt and log in float32; 0.01 when n < k + 1. */
export function knnLogScales(positions, n) {
  const k = 3, out = new Float32Array(n);
  if (n >= k + 1) {
    const d = knnDistances(positions, n, k + 1), lo = f32(1e-7);
    for (let i = 0; i < n; i++) {
      const a = d[4 * i + 1] ** 2, b = d[4 * i + 2] ** 2, c = d[4 * i + 3] ** 2;
      let m = f32(((a + b) + c) / 3);
      if (m < lo) m = lo;
      out[i] = Math.log(f32(Math.sqrt(m)));
    }
  } else {
    out.fill(Math.log(f32(0.01)));
  }
  return out;
}

/** trainer/data/colmap.py load_colmap. `downsample: null` applies PERF-GS's Mip-NeRF 360 rule, which needs the scene
 * directory's name, its parent's name and the parent's subdirectory names (scene_name, parent_name, parent_dirs).
 * `log` receives the lines PERF-GS prints. */
export async function loadColmap(files, { width = null, height = null, downsample = 1, init_opacity = 0.1, scene_name = '', parent_name = '', parent_dirs = [], log = null } = {}) {
  if (downsample === null || downsample === undefined) {
    downsample = 4;
    if (['bonsai', 'counter', 'kitchen', 'room'].includes(scene_name.toLowerCase())) {
      const knownRoot = ['360_v2', 'mipnerf360', 'mipnerf360_v2'].includes(parent_name.toLowerCase());
      const released = files.has('poses_bounds.npy') && isDir(files, 'images_2');
      if (knownRoot || released || ['bicycle', 'garden', 'stump'].every((s) => parent_dirs.includes(s))) downsample = 2;
    }
  }
  if (downsample < 1) throw new Error('ValueError: --downsample must be at least 1');
  const imgDir = downsample > 1 && exists(files, `images_${downsample}`) ? `images_${downsample}` : 'images';
  const [sparseDir, fmt] = findSparseDir(files);
  if (sparseDir === null) throw new Error('FileNotFoundError: No COLMAP sparse reconstruction found in sparse/0/ (tried text/*.txt, *.txt, *.bin)');
  let cams, imgs, pts;
  if (fmt === 'text') {
    cams = parseCameras(await readBytes(files, `${sparseDir}/cameras.txt`));
    imgs = parseImages(await readBytes(files, `${sparseDir}/images.txt`));
    pts = parsePoints3d(await readBytes(files, `${sparseDir}/points3D.txt`));
  } else {
    cams = parseCamerasBin(await readBytes(files, `${sparseDir}/cameras.bin`));
    imgs = parseImagesBin(await readBytes(files, `${sparseDir}/images.bin`));
    pts = parsePoints3dBin(await readBytes(files, `${sparseDir}/points3D.bin`));
  }
  imgs = imgs.slice().sort((a, b) => comparePyStr(a.name, b.name));
  const camOf = (rec) => { const c = cams.get(rec.camera_id); if (!c) throw new Error(`KeyError: ${rec.camera_id}`); return c; };

  const sizeCounts = new Map();
  for (const rec of imgs) {
    const cam = camOf(rec), key = `${cam.width}x${cam.height}`;
    const s = sizeCounts.get(key) ?? { w: cam.width, h: cam.height, n: 0 };
    s.n++; sizeCounts.set(key, s);
  }
  let native = null;
  for (const s of sizeCounts.values()) if (!native || s.n > native.n || (s.n === native.n && s.w * s.h > native.w * native.h)) native = s;
  if (!native) throw new Error('ValueError: max() arg is an empty sequence');
  const uniform = sizeCounts.size === 1;
  if (!uniform && log) {
    const spread = [...sizeCounts.values()].sort((a, b) => b.n - a.n).map((s) => `${s.w}x${s.h}x${s.n}`).join(', ');
    log(`[colmap] ${sizeCounts.size} native camera sizes in this model (${spread}) - typical of an undistorted reconstruction. Rendering at the most common size (${native.w}x${native.h}); the other ${imgs.length - native.n} views are resampled on load and keep their own intrinsics.`);
  }
  if (width === null || height === null) {
    let diskW = null, diskH = null;
    if (uniform && imgDir !== 'images') {
      const prefix = `${imgDir}/`;
      const names = [...files.keys()].filter((k) => k.startsWith(prefix) && !k.slice(prefix.length).includes('/')).map((k) => k.slice(prefix.length)).sort(comparePyStr);
      const sample = names.find((nm) => ['.jpg', '.jpeg', '.png'].includes(pySuffix(nm).toLowerCase()));
      if (sample !== undefined) {
        try { [diskW, diskH] = imageSizeFromHeader(await readBytes(files, prefix + sample)); } catch { diskW = diskH = null; }
      }
    }
    if (width === null) width = diskW ?? Math.floor(native.w / downsample);
    if (height === null) height = diskH ?? Math.floor(native.h / downsample);
  }

  const images = imgs.map((rec) => {
    const cam = camOf(rec);
    const sx = width / cam.width, sy = height / cam.height; // per-camera scale
    const vm = viewMatrix(rec.qw, rec.qx, rec.qy, rec.qz, rec.tx, rec.ty, rec.tz);
    const pm = projectionMatrix(cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy, width, height);
    return new ColmapImageEntry(rec.image_id, rec.name, new Camera(vm, pm, [width, height]));
  });

  const n = pts.positions.length / 3;
  const logScale = knnLogScales(pts.positions, n);
  const logScales = new Float32Array(n * 3), rotQuats = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { logScales[3 * i] = logScales[3 * i + 1] = logScales[3 * i + 2] = logScale[i]; rotQuats[4 * i] = 1; }
  const initialPoints = {
    means: pts.positions,
    log_scales: logScales,
    rot_quats: rotQuats,
    opacities: new Float32Array(n).fill(init_opacity), // probabilities; converted to logits on upload
    color_logits: srgbColorsToSh0(pts.colors), // SH band-0 (DC) coefficients
  };

  // Camera bounding-sphere radius * 1.1 (the 3DGS convention).
  const m = imgs.length, centres = new Float64Array(m * 3);
  for (let i = 0; i < m; i++) {
    const r = imgs[i], R = quatWxyzToRotmat(r.qw, r.qx, r.qy, r.qz);
    for (let c = 0; c < 3; c++) centres[3 * i + c] = (-R[c] * r.tx + -R[3 + c] * r.ty) + -R[6 + c] * r.tz;
  }
  const mean = [0, 0, 0];
  for (let i = 0; i < m; i++) for (let c = 0; c < 3; c++) mean[c] += centres[3 * i + c];
  for (let c = 0; c < 3; c++) mean[c] /= m;
  let maxNorm = -Infinity;
  for (let i = 0; i < m; i++) {
    const d0 = centres[3 * i] - mean[0], d1 = centres[3 * i + 1] - mean[1], d2 = centres[3 * i + 2] - mean[2];
    maxNorm = Math.max(maxNorm, Math.sqrt((d0 * d0 + d1 * d1) + d2 * d2));
  }
  return new ColmapDataset({ images, imageDir: imgDir, initialPoints, sceneExtent: maxNorm * 1.1, downsample });
}

/** The resize step of trainer/data/colmap.py load_colmap_image on the decoded uint8 image ({width, height, channels: 3 | 4,
 * data}): INTER_AREA when shrinking both axes, INTER_LINEAR otherwise; uint8 out (the cv2.resize result). */
/** Port option alpha_premultiply: an RGBA image's colours multiplied by its alpha (composited over black, as the
 * rasteriser renders: C = sum of weight times colour, alpha = 1 - T), before the resize. RGB images pass through. */
export function premultiplyU8(decoded) {
  if (decoded.channels !== 4) return decoded;
  const d = decoded.data;
  for (let i = 0; i < d.length; i += 4) { const a = d[i + 3]; for (let c = 0; c < 3; c++) d[i + c] = Math.round((d[i + c] * a) / 255); }
  return decoded;
}

export function resizeColmapImageU8(decoded, width, height) {
  const { width: w, height: h, channels: cn } = decoded;
  let data = decoded.data;
  if (cn !== 3 && cn !== 4) throw new Error(`OSError: unsupported ${cn}-channel image`);
  if (w !== width || h !== height) {
    const shrinking = width <= w && height <= h;
    data = shrinking ? resizeArea(data, w, h, cn, width, height) : resizeLinear(data, w, h, cn, width, height);
  }
  return { width, height, channels: cn, data };
}

/** The pixel half of trainer/data/colmap.py load_colmap_image: `decoded` is the uint8 RGB or RGBA image after cvtColor
 * ({width, height, channels: 3 | 4, data}); returns float32 sRGB in [0, 1] at (width, height), INTER_AREA when shrinking
 * both axes, INTER_LINEAR otherwise, scaled by cv2.multiply. */
export function loadColmapImagePixels(decoded, width, height) {
  const r = resizeColmapImageU8(decoded, width, height);
  return { width, height, channels: r.channels, data: multiplyU8ToF32(r.data, 1.0 / 255) };
}

/** trainer/data/colmap.py load_colmap_image */
export async function loadColmapImage(entry, imageDir, width, height, loadAlpha, files, { decode = decodeImage, device = null } = {}) {
  const path = `${imageDir}/${entry.imageName}`;
  if (!files.has(path)) throw new Error(`FileNotFoundError: image not found: ${path}`);
  const decoded = await decode(await readBytes(files, path), { loadAlpha, device });
  return loadColmapImagePixels(decoded, width, height);
}
