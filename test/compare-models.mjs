// Compares two COLMAP binary models of the same images (e.g. GLOMAP in the browser against the
// native `glomap mapper`): the similarity that best maps B's camera centres onto A's (Horn), then
// per image the rotation and centre differences, per camera the intrinsics, and the point counts.
//
//   node test/compare-models.mjs A_DIR B_DIR
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { readColmapBinary } from "../src/colmap-files.ts";

const load = (dir) =>
  readColmapBinary({
    cameras: readFileSync(join(dir, "cameras.bin")),
    images: readFileSync(join(dir, "images.bin")),
    points3D: readFileSync(join(dir, "points3D.bin")),
  });

const centre = (R, t) => [0, 1, 2].map((c) => -(R[c] * t[0] + R[3 + c] * t[1] + R[6 + c] * t[2]));
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const max = (a) => a.reduce((m, v) => Math.max(m, v), 0);

/** Symmetric eigen-decomposition (Jacobi); returns the eigenvector of the largest eigenvalue. */
function topEigenvector(A) {
  const n = A.length, a = A.map((r) => [...r]), V = a.map((_, i) => a.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return V.map((r) => r[best]);
}

/** Similarity (s, R, t) minimising |A - (s R B + t)|² (Horn 1987). */
function similarity(A, B) {
  const n = A.length, ma = [0, 1, 2].map((c) => A.reduce((s, p) => s + p[c], 0) / n), mb = [0, 1, 2].map((c) => B.reduce((s, p) => s + p[c], 0) / n);
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let va = 0, vb = 0;
  for (let i = 0; i < n; i++) {
    const a = A[i].map((v, c) => v - ma[c]), b = B[i].map((v, c) => v - mb[c]);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += b[r] * a[c];
    va += a[0] ** 2 + a[1] ** 2 + a[2] ** 2;
    vb += b[0] ** 2 + b[1] ** 2 + b[2] ** 2;
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const [w, x, y, z] = topEigenvector(N);
  const R = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
  const s = Math.sqrt(va / vb);
  const t = ma.map((m, r) => m - s * (R[r][0] * mb[0] + R[r][1] * mb[1] + R[r][2] * mb[2]));
  return { s, R, t };
}

const [dirA, dirB] = process.argv.slice(2);
const A = load(dirA), B = load(dirB);
const byName = new Map(B.images.map((im) => [im.name, im]));
const common = A.images.filter((im) => byName.has(im.name));
console.log(`images: A ${A.images.length}, B ${B.images.length}, common ${common.length}`);
console.log(`points: A ${A.points.length}, B ${B.points.length} (${((100 * (B.points.length - A.points.length)) / A.points.length).toFixed(2)} %)`);
const cA = common.map((im) => centre(im.R, im.t)), cB = common.map((im) => centre(byName.get(im.name).R, byName.get(im.name).t));
// Robust: refit on the cameras within 5 times the median residual, twice.
let sim = similarity(cA, cB), inl = cA.map((_, i) => i);
for (let pass = 0; pass < 2; pass++) {
  const res = cB.map((b, i) => {
    const m = sim.R.map((r, k) => sim.s * (r[0] * b[0] + r[1] * b[1] + r[2] * b[2]) + sim.t[k]);
    return Math.hypot(m[0] - cA[i][0], m[1] - cA[i][1], m[2] - cA[i][2]);
  });
  const cut = 5 * median(res);
  inl = res.map((r, i) => (r <= cut ? i : -1)).filter((i) => i >= 0);
  sim = similarity(inl.map((i) => cA[i]), inl.map((i) => cB[i]));
}
console.log(`similarity fitted on ${inl.length} of ${cA.length} cameras`);
const mean = [0, 1, 2].map((c) => cA.reduce((s, p) => s + p[c], 0) / cA.length);
const extent = median(cA.map((p) => Math.hypot(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2])));
const pos = [], rot = [];
common.forEach((im, i) => {
  const b = cB[i], m = sim.R.map((r, k) => sim.s * (r[0] * b[0] + r[1] * b[1] + r[2] * b[2]) + sim.t[k]);
  pos.push(Math.hypot(m[0] - cA[i][0], m[1] - cA[i][1], m[2] - cA[i][2]) / extent);
  // Rotation of A's camera against B's mapped into A's frame: R_A (R_B R_sim^T)^T.
  const RB = byName.get(im.name).R, RA = im.R;
  const RBm = [0, 1, 2].map((r) => [0, 1, 2].map((c) => RB[3 * r] * sim.R[c][0] + RB[3 * r + 1] * sim.R[c][1] + RB[3 * r + 2] * sim.R[c][2]));
  let tr = 0;
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += RA[3 * r + c] * RBm[r][c];
  rot.push((Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180) / Math.PI);
});
console.log(`centres (of the median distance to their mean): median ${(100 * median(pos)).toFixed(4)} %, max ${(100 * max(pos)).toFixed(4)} %`);
console.log(`rotations (deg): median ${median(rot).toFixed(4)}, max ${max(rot).toFixed(4)}`);
// Alignment-free: relative rotations of every pair of cameras, A against B.
const relErr = [];
const mul = (X, Y, tx, ty) => [0, 1, 2].map((r) => [0, 1, 2].map((c) => [0, 1, 2].reduce((acc, k) => acc + (tx ? X[3 * k + r] : X[3 * r + k]) * (ty ? Y[3 * c + k] : Y[3 * k + c]), 0)));
for (let i = 0; i < common.length; i += 1)
  for (let j = i + 1; j < common.length; j += 7) {
    const a = mul(common[i].R, common[j].R, false, true), bi = byName.get(common[i].name).R, bj = byName.get(common[j].name).R, b = mul(bi, bj, false, true);
    let tr = 0;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += a[r][c] * b[r][c];
    relErr.push((Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180) / Math.PI);
  }
console.log(`relative rotations (deg, ${relErr.length} pairs): median ${median(relErr).toFixed(4)}, 90th percentile ${[...relErr].sort((x, y) => x - y)[Math.floor(0.9 * relErr.length)].toFixed(4)}, max ${max(relErr).toFixed(4)}`);
const worst = common.map((im, i) => [im.name, pos[i], rot[i]]).sort((x, y) => y[1] - x[1]).slice(0, 5);
console.log(`worst centres: ${worst.map(([n, p, r]) => `${n} ${(100 * p).toFixed(2)} % ${r.toFixed(2)} deg`).join("; ")}`);
const df = [], dk = [];
for (const im of common) {
  const a = A.cameras.get(im.cameraId), b = B.cameras.get(byName.get(im.name).cameraId);
  df.push(Math.abs(a.focal / b.focal - 1));
  dk.push(Math.abs((a.k ?? 0) - (b.k ?? 0)));
}
console.log(`focal: median ${(100 * median(df)).toFixed(4)} %, max ${(100 * max(df)).toFixed(4)} %; k: median ${median(dk).toExponential(2)}, max ${max(dk).toExponential(2)}`);
const errA = median(A.points.map((p) => p.error)), errB = median(B.points.map((p) => p.error));
const lenA = A.points.reduce((s, p) => s + p.track.length, 0) / A.points.length, lenB = B.points.reduce((s, p) => s + p.track.length, 0) / B.points.length;
console.log(`point error median: A ${errA.toFixed(4)} px, B ${errB.toFixed(4)} px; mean track length: A ${lenA.toFixed(3)}, B ${lenB.toFixed(3)}`);
