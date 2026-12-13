// COLMAP sparse model files (cameras.bin, images.bin, points3D.bin), as
// written by `colmap model_converter --output_type BIN`. Every keypoint
// becomes a POINTS2D entry, linked to its 3D point or −1.

import type { Camera, Features, Reconstruction } from "./types.ts";

class Writer {
  private buf = new Uint8Array(1 << 16);
  private view = new DataView(this.buf.buffer);
  private o = 0;
  private grow(n: number) {
    if (this.o + n <= this.buf.length) return;
    let size = this.buf.length * 2;
    while (size < this.o + n) size *= 2;
    const next = new Uint8Array(size);
    next.set(this.buf);
    this.buf = next;
    this.view = new DataView(next.buffer);
  }
  u8(v: number) {
    this.grow(1);
    this.view.setUint8(this.o, v);
    this.o += 1;
  }
  i32(v: number) {
    this.grow(4);
    this.view.setInt32(this.o, v, true);
    this.o += 4;
  }
  u32(v: number) {
    this.grow(4);
    this.view.setUint32(this.o, v, true);
    this.o += 4;
  }
  u64(v: number) {
    this.grow(8);
    this.view.setBigUint64(this.o, BigInt(v), true);
    this.o += 8;
  }
  i64(v: number) {
    this.grow(8);
    this.view.setBigInt64(this.o, BigInt(v), true);
    this.o += 8;
  }
  f64(v: number) {
    this.grow(8);
    this.view.setFloat64(this.o, v, true);
    this.o += 8;
  }
  str(s: string) {
    const b = new TextEncoder().encode(s);
    this.grow(b.length + 1);
    this.buf.set(b, this.o);
    this.o += b.length;
    this.u8(0);
  }
  bytes() {
    return this.buf.slice(0, this.o);
  }
}

/** Unit quaternion (w, x, y, z) of a row-major rotation matrix. */
export function quaternion(R: ArrayLike<number>): [number, number, number, number] {
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = Array.from(R);
  const tr = m00 + m11 + m22;
  let q: [number, number, number, number];
  if (tr > 0) {
    const s = 2 * Math.sqrt(1 + tr);
    q = [s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s];
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    q = [(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s];
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    q = [(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4];
  }
  const n = Math.hypot(...q) * (q[0] < 0 ? -1 : 1);
  return q.map((v) => v / n) as [number, number, number, number];
}

/**
 * The reconstruction as COLMAP binary files (`features`: those it was built from): one camera,
 * or with a camera per image, camera i + 1 for image i (registered images only).
 */
export function toColmapBinary(
  rec: Reconstruction, features: Features[],
  /** Maps each keypoint (image index, x, y) to the point written, e.g. into undistorted images. */
  keypoint?: (image: number, x: number, y: number) => [number, number],
): Record<"cameras.bin" | "images.bin" | "points3D.bin", Uint8Array> {
  const cams = new Writer();
  const perImage = rec.images.some((im) => im.registered && im.camera);
  const list: [number, Camera][] = perImage
    ? rec.images.flatMap((im, i) => (im.registered && im.camera ? [[i + 1, im.camera] as [number, Camera]] : []))
    : [[1, rec.camera]];
  cams.u64(list.length);
  for (const [id, c] of list) {
    cams.u32(id);
    cams.i32(c.model === "SIMPLE_RADIAL" ? 2 : c.model === "PINHOLE" ? 1 : 0);
    cams.u64(c.width);
    cams.u64(c.height);
    cams.f64(c.focal);
    if (c.model === "PINHOLE") cams.f64(c.focalY ?? c.focal);
    cams.f64(c.cx);
    cams.f64(c.cy);
    if (c.model === "SIMPLE_RADIAL") cams.f64(c.k ?? 0);
  }

  // 3D point id (1-based) of each observed keypoint
  const pointOf = rec.images.map((_, i) => new Int32Array(features[i].count).fill(-1));
  rec.points.forEach((p, j) => {
    for (const [i, k] of p.track) pointOf[i][k] = j + 1;
  });

  const images = new Writer();
  images.u64(rec.images.filter((im) => im.registered).length);
  rec.images.forEach((im, i) => {
    if (!im.registered || !im.R || !im.t) return;
    images.u32(i + 1);
    quaternion(im.R).forEach((v) => images.f64(v));
    im.t.forEach((v) => images.f64(v));
    images.u32(perImage ? i + 1 : 1);
    images.str(im.name);
    const f = features[i];
    images.u64(f.count);
    for (let k = 0; k < f.count; k++) {
      const [x, y] = keypoint ? keypoint(i, f.keypoints[6 * k], f.keypoints[6 * k + 1]) : [f.keypoints[6 * k], f.keypoints[6 * k + 1]];
      images.f64(x);
      images.f64(y);
      images.i64(pointOf[i][k]);
    }
  });

  const pts = new Writer();
  pts.u64(rec.points.length);
  rec.points.forEach((p, j) => {
    pts.u64(j + 1);
    p.xyz.forEach((v) => pts.f64(v));
    p.color.forEach((v) => pts.u8(v));
    pts.f64(p.error);
    pts.u64(p.track.length);
    for (const [i, k] of p.track) {
      pts.u32(i + 1);
      pts.u32(k);
    }
  });
  return { "cameras.bin": cams.bytes(), "images.bin": images.bytes(), "points3D.bin": pts.bytes() };
}

/** A COLMAP binary model as read back (ids as in the files). */
export interface ColmapModel {
  cameras: Map<number, Camera>;
  images: { id: number; name: string; cameraId: number; R: Float64Array; t: [number, number, number]; xy: Float64Array; point3D: BigInt64Array }[];
  points: { id: number; xyz: [number, number, number]; color: [number, number, number]; error: number; track: [number, number][] }[];
}

const MODEL_PARAMS: Record<number, [Camera["model"] | null, number]> = {
  0: ["SIMPLE_PINHOLE", 3], 1: ["PINHOLE", 4], 2: ["SIMPLE_RADIAL", 4], 3: [null, 5], 4: [null, 8], 5: [null, 8], 6: [null, 12], 7: [null, 5], 8: [null, 4], 9: [null, 5], 10: [null, 12],
};

/** Rotation matrix (row-major) of a unit quaternion (w, x, y, z). */
export function rotation(w: number, x: number, y: number, z: number): Float64Array {
  return Float64Array.of(
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  );
}

/** Reads cameras.bin, images.bin and points3D.bin (`colmap ... --output_type BIN`, GLOMAP's sparse/0). */
export function readColmapBinary(files: { cameras: Uint8Array; images: Uint8Array; points3D: Uint8Array }): ColmapModel {
  const reader = (b: Uint8Array) => {
    const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
    let o = 0;
    return {
      u8: () => v.getUint8(o++),
      i32: () => ((o += 4), v.getInt32(o - 4, true)),
      u32: () => ((o += 4), v.getUint32(o - 4, true)),
      u64: () => ((o += 8), Number(v.getBigUint64(o - 8, true))),
      i64: () => ((o += 8), v.getBigInt64(o - 8, true)),
      f64: () => ((o += 8), v.getFloat64(o - 8, true)),
      str: () => {
        let e = o;
        while (b[e] !== 0) e++;
        const s = new TextDecoder().decode(b.subarray(o, e));
        o = e + 1;
        return s;
      },
    };
  };
  const cameras = new Map<number, Camera>();
  const c = reader(files.cameras);
  for (let n = c.u64(); n > 0; n--) {
    const id = c.u32(), modelId = c.i32(), width = c.u64(), height = c.u64();
    const [model, np] = MODEL_PARAMS[modelId] ?? [null, 0];
    const p = Array.from({ length: np }, c.f64);
    if (!model) throw new Error(`camera model ${modelId} is not supported`);
    cameras.set(id, model === "PINHOLE"
      ? { model, width, height, focal: p[0], focalY: p[1], cx: p[2], cy: p[3] }
      : { model, width, height, focal: p[0], cx: p[1], cy: p[2], ...(model === "SIMPLE_RADIAL" ? { k: p[3] } : {}) });
  }
  const images: ColmapModel["images"] = [];
  const im = reader(files.images);
  for (let n = im.u64(); n > 0; n--) {
    const id = im.u32(), q = [im.f64(), im.f64(), im.f64(), im.f64()], t: [number, number, number] = [im.f64(), im.f64(), im.f64()];
    const cameraId = im.u32(), name = im.str(), np = im.u64();
    const xy = new Float64Array(2 * np), point3D = new BigInt64Array(np);
    for (let k = 0; k < np; k++) {
      xy[2 * k] = im.f64();
      xy[2 * k + 1] = im.f64();
      point3D[k] = im.i64();
    }
    images.push({ id, name, cameraId, R: rotation(q[0], q[1], q[2], q[3]), t, xy, point3D });
  }
  const points: ColmapModel["points"] = [];
  const pt = reader(files.points3D);
  for (let n = pt.u64(); n > 0; n--) {
    const id = pt.u64(), xyz: [number, number, number] = [pt.f64(), pt.f64(), pt.f64()];
    const color: [number, number, number] = [pt.u8(), pt.u8(), pt.u8()];
    const error = pt.f64(), len = pt.u64();
    const track: [number, number][] = [];
    for (let k = 0; k < len; k++) track.push([pt.u32(), pt.u32()]);
    points.push({ id, xyz, color, error, track });
  }
  return { cameras, images, points };
}

/**
 * A point's colour as `Reconstruction::ExtractColorsForAllImages` gives it when the mapper has the
 * images (`--image_path`): the mean of the bilinear samples at its observations, rounded; black
 * if none. Without `colorSamples`, the first observation's pixel.
 */
export function pointColor(features: Features[], track: [number, number][]): [number, number, number] {
  if (!track.length) return [0, 0, 0];
  if (!features[track[0][0]].colorSamples) {
    const [i, k] = track[0];
    const c = features[i].colors;
    return [c[3 * k], c[3 * k + 1], c[3 * k + 2]];
  }
  const sum = [0, 0, 0];
  let count = 0;
  for (const [i, k] of track) {
    const s = features[i].colorSamples!;
    if (Number.isNaN(s[3 * k])) continue;
    for (let c = 0; c < 3; c++) sum[c] += s[3 * k + c];
    count++;
  }
  return count ? (sum.map((v) => Math.round(v / count)) as [number, number, number]) : [0, 0, 0];
}

/**
 * The reconstruction a COLMAP model describes, in input order (`names`; images it does not hold are
 * unregistered): a camera per image when the model has several, its one camera shared otherwise (so
 * the files written back keep one camera, as COLMAP and GLOMAP write them), tracks as (input index,
 * keypoint index), colours by `pointColor`.
 */
export function fromColmapModel(model: ColmapModel, names: string[], features: Features[]): Reconstruction {
  const index = new Map(names.map((n, i) => [n, i]));
  const byId = new Map<number, number>();
  const images: Reconstruction["images"] = names.map((name) => ({ name, registered: false, R: null, t: null }));
  for (const im of model.images) {
    const i = index.get(im.name);
    if (i === undefined) throw new Error(`the model has an image not in the input: ${im.name}`);
    byId.set(im.id, i);
    images[i] = model.cameras.size > 1
      ? { name: im.name, registered: true, R: im.R, t: im.t, camera: model.cameras.get(im.cameraId) }
      : { name: im.name, registered: true, R: im.R, t: im.t };
  }
  const points = model.points.map((p) => {
    const track = p.track.map(([id, k]) => [byId.get(id)!, k] as [number, number]);
    return { xyz: p.xyz, color: pointColor(features, track), error: p.error, track };
  });
  const first = images.find((im) => im.registered);
  const camera = first?.camera ?? model.cameras.values().next().value;
  if (!camera) throw new Error("the model has no camera");
  return { camera, images, points };
}
