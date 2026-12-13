// trainer/data/ply.py: load_ply and write_gaussian_ply, with plyfile's header text and binary layout (plyfile 1.x,
// PlyData(..., text=False) on a little-endian host).
import { f32, pyFloat, pyInt, pyFloatRepr, pyStrip, pySplit } from './pycompat.js';
import { parseStrength } from './lens.js';

const VIGNETTING_COMMENT = 'trainer natural_vignetting_v1 cos4_srgb_2.2';
const STRENGTH_COMMENT = 'trainer natural_vignetting_strength_v2 ';
const MIP_COMMENT = 'trainer mip_kernel_size_v1 ';
const PLY_REQUIRED_FIELDS = ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2'];
const TYPES = {
  char: ['Int8', 1], int8: ['Int8', 1], uchar: ['Uint8', 1], uint8: ['Uint8', 1], short: ['Int16', 2], int16: ['Int16', 2],
  ushort: ['Uint16', 2], uint16: ['Uint16', 2], int: ['Int32', 4], int32: ['Int32', 4], uint: ['Uint32', 4], uint32: ['Uint32', 4],
  float: ['Float32', 4], float32: ['Float32', 4], double: ['Float64', 8], float64: ['Float64', 8],
};

/** plyfile PlyData.read: {format, comments, obj_info, elements: [{name, count, comments, properties, data: Map name -> array}]} */
export function parsePly(bytes) {
  let o = 0;
  const readLine = () => {
    const e = bytes.indexOf(0x0a, o);
    if (e < 0) throw new Error('PlyHeaderParseError: early end-of-file');
    const s = new TextDecoder('ascii').decode(bytes.subarray(o, e));
    o = e + 1;
    return pyStrip(s);
  };
  if (readLine() !== 'ply') throw new Error("PlyHeaderParseError: expected 'ply'");
  const ply = { format: null, comments: [], obj_info: [], elements: [] };
  for (;;) {
    const line = readLine();
    const sp = line.search(/\s/);
    const keyword = sp < 0 ? line : line.slice(0, sp), data = sp < 0 ? '' : pyStrip(line.slice(sp));
    if (keyword === 'end_header') break;
    if (keyword === 'format') {
      const f = pySplit(data);
      if (f.length !== 2 || f[1] !== '1.0') throw new Error('PlyHeaderParseError: bad format line');
      ply.format = f[0];
    } else if (keyword === 'comment') {
      (ply.elements.length ? ply.elements[ply.elements.length - 1].comments : ply.comments).push(data);
    } else if (keyword === 'obj_info') {
      ply.obj_info.push(data);
    } else if (keyword === 'element') {
      const f = pySplit(data);
      ply.elements.push({ name: f[0], count: pyInt(f[1]), comments: [], properties: [], data: new Map() });
    } else if (keyword === 'property') {
      const f = pySplit(data), el = ply.elements[ply.elements.length - 1];
      if (f[0] === 'list') el.properties.push({ name: f[3], countType: f[1], type: f[2] });
      else el.properties.push({ name: f[1], type: f[0] });
    } else throw new Error(`PlyHeaderParseError: unexpected '${keyword}'`);
  }
  if (!['ascii', 'binary_little_endian', 'binary_big_endian'].includes(ply.format)) throw new Error('PlyHeaderParseError: missing format');
  if (ply.format === 'ascii') {
    const tokens = new TextDecoder('ascii').decode(bytes.subarray(o)).split(/\s+/).filter((t) => t !== '');
    let t = 0;
    for (const el of ply.elements) {
      const cols = el.properties.map((p) => (p.countType ? new Array(el.count) : new Float64Array(el.count)));
      for (let r = 0; r < el.count; r++) el.properties.forEach((p, j) => {
        if (p.countType) { const c = pyInt(tokens[t++]); cols[j][r] = tokens.slice(t, t + c).map(Number); t += c; }
        else cols[j][r] = TYPES[p.type][0].startsWith('Float') ? pyFloat(tokens[t++]) : pyInt(tokens[t++]);
      });
      el.properties.forEach((p, j) => el.data.set(p.name, cols[j]));
    }
    return ply;
  }
  const le = ply.format === 'binary_little_endian';
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (const el of ply.elements) {
    const props = el.properties.map((p) => ({ ...p, get: `get${TYPES[p.type][0]}`, size: TYPES[p.type][1], cget: p.countType && `get${TYPES[p.countType][0]}`, csize: p.countType && TYPES[p.countType][1] }));
    const cols = props.map((p) => (p.countType ? new Array(el.count) : new Float64Array(el.count)));
    for (let r = 0; r < el.count; r++) {
      for (let j = 0; j < props.length; j++) {
        const p = props[j];
        if (p.countType) {
          const c = dv[p.cget](o, le); o += p.csize;
          const items = new Array(c);
          for (let i = 0; i < c; i++) { items[i] = dv[p.get](o, le); o += p.size; }
          cols[j][r] = items;
        } else { cols[j][r] = dv[p.get](o, le); o += p.size; }
      }
    }
    props.forEach((p, j) => el.data.set(p.name, cols[j]));
  }
  return ply;
}

function lensMetadata(comments) {
  const values = comments.filter((c) => c.startsWith(STRENGTH_COMMENT)).map((c) => parseStrength(c.slice(STRENGTH_COMMENT.length)));
  if (comments.includes(VIGNETTING_COMMENT)) values.push(true);
  if (values.length > 1) throw new Error('ValueError: Ambiguous Gaussian PLY lens metadata');
  return values.length ? { natural_vignetting: values[0] } : {};
}

function mipMetadata(comments, vertex, opacityLogits, restFloats) {
  const headers = comments.filter((c) => c.startsWith(MIP_COMMENT)).map((c) => pySplit(c.slice(MIP_COMMENT.length)));
  if (!headers.length) return {};
  if (headers.length !== 1 || headers[0].length !== 2 || !vertex.data.has('filter_3D')) throw new Error('ValueError: Invalid Gaussian PLY Mip metadata');
  const kernel = pyFloat(headers[0][0]), degree = pyInt(headers[0][1]);
  const footprint = Float32Array.from(vertex.data.get('filter_3D'));
  if (!Number.isFinite(kernel) || kernel < 0 || degree < 0 || degree > 3 || ((degree + 1) ** 2 - 1) * 3 > restFloats
      || !footprint.every(Number.isFinite) || footprint.some((v) => v < 0)) {
    throw new Error('ValueError: Invalid Gaussian PLY Mip filter, kernel size, or active SH degree');
  }
  return { filter_3d: footprint, mip_kernel_size: kernel, active_sh_degree: degree, opacity_logits: opacityLogits };
}

/** trainer/data/ply.py load_ply on the bytes of a .ply file. Keys as in PERF-GS; features_rest is coefficient-major. */
export function loadPly(bytes) {
  if (bytes instanceof ArrayBuffer) bytes = new Uint8Array(bytes);
  const ply = parsePly(bytes);
  const vertex = ply.elements.filter((e) => e.name === 'vertex').pop();
  if (!vertex) throw new Error("ValueError: ply has no 'vertex' element");
  const available = new Set(vertex.properties.map((p) => p.name));
  const missing = PLY_REQUIRED_FIELDS.filter((f) => !available.has(f));
  if (missing.length) throw new Error(`ValueError: ply missing required fields: [${missing.map((m) => `'${m}'`).join(', ')}]`);
  const n = vertex.count;
  const stack = (names) => {
    const out = new Float32Array(n * names.length), cols = names.map((nm) => vertex.data.get(nm));
    for (let i = 0; i < n; i++) for (let j = 0; j < names.length; j++) out[i * names.length + j] = cols[j][i];
    return out;
  };
  const means = stack(['x', 'y', 'z']), logScales = stack(['scale_0', 'scale_1', 'scale_2']), rotQuats = stack(['rot_0', 'rot_1', 'rot_2', 'rot_3']);
  if (!means.every(Number.isFinite)) throw new Error('ValueError: non-finite means');
  if (!logScales.every(Number.isFinite)) throw new Error('ValueError: non-finite log_scales');
  if (!rotQuats.every(Number.isFinite)) throw new Error('ValueError: non-finite rot_quats');
  let zero = 0;
  const tiny = f32(1e-8);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < 4; j++) s = f32(s + f32(rotQuats[4 * i + j] * rotQuats[4 * i + j]));
    if (f32(Math.sqrt(s)) < tiny) zero++;
  }
  if (zero) throw new Error(`ValueError: ${zero} zero quaternions`);
  const opacityLogit = Float32Array.from(vertex.data.get('opacity'));
  const opacities = new Float32Array(n);
  for (let i = 0; i < n; i++) opacities[i] = 1.0 / f32(1.0 + f32(Math.exp(-opacityLogit[i])));
  const fDc = stack(['f_dc_0', 'f_dc_1', 'f_dc_2']);
  const restNames = [...available].filter((nm) => nm.startsWith('f_rest_')).sort((a, b) => pyInt(a.slice(a.lastIndexOf('_') + 1)) - pyInt(b.slice(b.lastIndexOf('_') + 1)));
  let featuresRest = null;
  if (restNames.length) {
    const rf = restNames.length;
    if (rf % 3) throw new Error(`ValueError: cannot reshape array of size ${n * rf} into shape (${n},3,${rf / 3})`);
    const coeffs = rf / 3, cols = restNames.map((nm) => vertex.data.get(nm));
    featuresRest = new Float32Array(n * rf);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) for (let k = 0; k < coeffs; k++) featuresRest[i * rf + k * 3 + c] = cols[c * coeffs + k][i];
  }
  return {
    ...lensMetadata(ply.comments),
    ...mipMetadata(ply.comments, vertex, opacityLogit, restNames.length),
    means, log_scales: logScales, rot_quats: rotQuats, opacities, color_logits: fDc, features_rest: featuresRest,
  };
}

/** trainer/data/ply.py write_gaussian_ply. `gaussians` holds the Gaussian3D record fields as flat float32 arrays
 * {mean n*3, sh0 n*3, opacity n (logit), log_scale n*3, rot_quat n*4}; features_rest is coefficient-major n*rest.
 * Returns the .ply file as an ArrayBuffer. mip_kernel_size is written as a Python float. */
export function writeGaussianPly(gaussians, { features_rest = null, natural_vignetting = 0.0, filter_3d = null, mip_kernel_size = 0.1, active_sh_degree = 0 } = {}) {
  const n = gaussians.opacity.length;
  const restFloats = features_rest && features_rest.length && n ? features_rest.length / n : 0;
  const names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'];
  for (let i = 0; i < restFloats; i++) names.push(`f_rest_${i}`);
  names.push('opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3');
  if (filter_3d !== null) names.push('filter_3D');
  const nf = names.length, op = 9 + restFloats, coeffs = restFloats / 3;
  const strength = parseStrength(natural_vignetting);
  const comments = [];
  if (filter_3d !== null) comments.push(`${MIP_COMMENT}${pyFloatRepr(mip_kernel_size)} ${active_sh_degree}`);
  if (strength === 1) comments.push(VIGNETTING_COMMENT);
  else if (strength) comments.push(STRENGTH_COMMENT + pyFloatRepr(strength));
  const lines = ['ply', 'format binary_little_endian 1.0', ...comments.map((c) => `comment ${c}`), `element vertex ${n}`, ...names.map((nm) => `property float ${nm}`), 'end_header'];
  const header = new TextEncoder().encode(`${lines.join('\n')}\n`);
  const out = new Uint8Array(header.length + n * nf * 4);
  out.set(header);
  const dv = new DataView(out.buffer, header.length);
  const put = (i, j, v) => dv.setFloat32((i * nf + j) * 4, v, true);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) { put(i, c, gaussians.mean[3 * i + c]); put(i, 3 + c, 0); put(i, 6 + c, gaussians.sh0[3 * i + c]); }
    for (let c = 0; c < 3; c++) for (let k = 0; k < coeffs; k++) put(i, 9 + c * coeffs + k, features_rest[i * restFloats + k * 3 + c]);
    put(i, op, gaussians.opacity[i]);
    for (let c = 0; c < 3; c++) put(i, op + 1 + c, gaussians.log_scale[3 * i + c]);
    for (let c = 0; c < 4; c++) put(i, op + 4 + c, gaussians.rot_quat[4 * i + c]);
    if (filter_3d !== null) put(i, op + 8, filter_3d[i]);
  }
  return out.buffer;
}

/**
 * The same splats as a standard 3DGS PLY for web viewers (SuperSplat, PlayCanvas, splat-transform), as
 * scripts/perfgs_bake.py writes it from writeGaussianPly's file. The 3D Mip-Splatting filter is folded into scale and
 * opacity as PERF-GS's project.slang applies it: scale' = sqrt(s^2 + f^2), opacity' = opacity * sqrt(prod(s^2) /
 * prod(s^2 + f^2)). The view-dependent 2D kernel stays in the renderer: the file carries `SplatRenderMode: mip`, read
 * as the antialiased model, and `perfgs mip_kernel_2d <k> sh_degree <d>`. SH bands above the active degree and the
 * normals are dropped; the vignetting comment is kept. Values are formed in double precision from the float32 values
 * of the training file, then stored as float32, as numpy does in the script.
 */
export function writeViewerPly(gaussians, { features_rest = null, natural_vignetting = 0.0, filter_3d = null, mip_kernel_size = 0.1, active_sh_degree = 0 } = {}) {
  const n = gaussians.opacity.length;
  const restFloats = features_rest && features_rest.length && n ? features_rest.length / n : 0, kStored = restFloats / 3;
  const degree = filter_3d !== null ? active_sh_degree : { 0: 0, 3: 1, 8: 2, 15: 3 }[kStored];
  const kKeep = (degree + 1) ** 2 - 1;
  const names = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2'];
  for (let i = 0; i < 3 * kKeep; i++) names.push(`f_rest_${i}`);
  names.push('opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3');
  const nf = names.length, op = 6 + 3 * kKeep;
  const strength = parseStrength(natural_vignetting);
  const comments = filter_3d !== null ? ['SplatRenderMode: mip', `perfgs mip_kernel_2d ${pyFloatRepr(mip_kernel_size)} sh_degree ${degree}`] : [];
  if (strength === 1) comments.push(VIGNETTING_COMMENT);
  else if (strength) comments.push(STRENGTH_COMMENT + pyFloatRepr(strength));
  const lines = ['ply', 'format binary_little_endian 1.0', ...comments.map((c) => `comment ${c}`), `element vertex ${n}`, ...names.map((nm) => `property float ${nm}`), 'end_header'];
  const header = new TextEncoder().encode(`${lines.join('\n')}\n`);
  const out = new Uint8Array(header.length + n * nf * 4);
  out.set(header);
  const dv = new DataView(out.buffer, header.length);
  const put = (i, j, v) => dv.setFloat32((i * nf + j) * 4, v, true);
  const s2 = new Float64Array(3), s2f = new Float64Array(3);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) { put(i, c, gaussians.mean[3 * i + c]); put(i, 3 + c, gaussians.sh0[3 * i + c]); }
    for (let c = 0; c < 3; c++) for (let k = 0; k < kKeep; k++) put(i, 6 + c * kKeep + k, features_rest[i * restFloats + k * 3 + c]);
    for (let c = 0; c < 4; c++) put(i, op + 4 + c, gaussians.rot_quat[4 * i + c]);
    const o = f32(gaussians.opacity[i]);
    if (filter_3d === null) {
      put(i, op, o);
      for (let c = 0; c < 3; c++) put(i, op + 1 + c, gaussians.log_scale[3 * i + c]);
      continue;
    }
    const f = f32(filter_3d[i]), f2 = f * f;
    for (let c = 0; c < 3; c++) { s2[c] = Math.exp(2.0 * f32(gaussians.log_scale[3 * i + c])); s2f[c] = s2[c] + f2; put(i, op + 1 + c, 0.5 * Math.log(s2f[c])); }
    const coef = Math.sqrt((s2[0] * s2[1] * s2[2]) / (s2f[0] * s2f[1] * s2f[2]));
    const a = Math.min(Math.max((1.0 / (1.0 + Math.exp(-o))) * coef, 1e-7), 1 - 1e-7);
    put(i, op, Math.log(a / (1.0 - a)));
  }
  return out.buffer;
}
