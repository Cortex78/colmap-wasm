import { test } from "node:test";
import assert from "node:assert/strict";
import { fromColmapModel, pointColor, readColmapBinary, toColmapBinary } from "../src/colmap-files.ts";
import type { Features, Reconstruction } from "../src/types.ts";

const features = (count: number, seed: number): Features => {
  const keypoints = new Float32Array(6 * count), colorSamples = new Float32Array(3 * count);
  for (let k = 0; k < count; k++) {
    keypoints.set([10 + k, 20 + 2 * k, 1, 0, 0, 1], 6 * k);
    colorSamples.set([seed + k + 0.25, 2 * k + 0.5, 255 - k], 3 * k);
  }
  return { width: 640, height: 480, count, keypoints, descriptors: new Uint8Array(128 * count), colors: new Uint8Array(3 * count), colorSamples };
};

test("COLMAP binary files read back what was written, per-image cameras and tracks included", () => {
  const f = [features(5, 0), features(4, 10), features(6, 20)];
  const rot = (a: number) => Float64Array.of(Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1);
  const rec: Reconstruction = {
    camera: { model: "SIMPLE_RADIAL", width: 640, height: 480, focal: 500, cx: 320, cy: 240, k: -0.01 },
    images: [
      { name: "a.jpg", registered: true, R: rot(0.1), t: [1, 2, 3], camera: { model: "SIMPLE_RADIAL", width: 640, height: 480, focal: 500, cx: 320, cy: 240, k: -0.01 } },
      { name: "b.jpg", registered: false, R: null, t: null },
      { name: "c.jpg", registered: true, R: rot(-0.2), t: [-1, 0, 2], camera: { model: "SIMPLE_RADIAL", width: 640, height: 480, focal: 510, cx: 321, cy: 239, k: 0.02 } },
    ],
    points: [
      { xyz: [0, 1, 5], color: [1, 2, 3], error: 0.5, track: [[0, 1], [2, 3]] },
      { xyz: [1, -1, 6], color: [4, 5, 6], error: 0.25, track: [[0, 4], [2, 0], [2, 5]] },
    ],
  };
  const files = toColmapBinary(rec, f);
  const model = readColmapBinary({ cameras: files["cameras.bin"], images: files["images.bin"], points3D: files["points3D.bin"] });
  assert.equal(model.cameras.size, 2);
  assert.equal(model.images.length, 2);
  const back = fromColmapModel(model, ["a.jpg", "b.jpg", "c.jpg"], f);
  assert.equal(back.images[1].registered, false);
  for (const i of [0, 2]) {
    assert.deepEqual(back.images[i].camera, rec.images[i].camera);
    assert.deepEqual(back.images[i].t, rec.images[i].t);
    back.images[i].R!.forEach((v, k) => assert.ok(Math.abs(v - rec.images[i].R![k]) < 1e-12));
  }
  assert.deepEqual(back.points.map((p) => p.track), rec.points.map((p) => p.track));
  assert.deepEqual(back.points.map((p) => p.xyz), rec.points.map((p) => p.xyz));
  // Colours as ExtractColorsForAllImages: the rounded mean of the samples.
  assert.deepEqual(back.points[0].color, [Math.round((1.25 + 23.25) / 2), Math.round((2.5 + 6.5) / 2), Math.round((254 + 252) / 2)]);
});

test("a model with one camera reads back with that camera shared and writes one camera again", () => {
  // GLOMAP's sparse/0 for a database with one shared camera: the trainer fits the lens only on a
  // model with one camera (PERF-GS's fit_lens_strength), so a shared camera must stay one camera.
  const f = [features(5, 0), features(4, 10)];
  const rot = (a: number) => Float64Array.of(Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1);
  const camera = { model: "SIMPLE_PINHOLE", width: 640, height: 480, focal: 500, cx: 320, cy: 240 } as Reconstruction["camera"];
  const rec: Reconstruction = {
    camera,
    images: [
      { name: "a.jpg", registered: true, R: rot(0.1), t: [1, 2, 3] },
      { name: "b.jpg", registered: true, R: rot(-0.2), t: [-1, 0, 2] },
    ],
    points: [{ xyz: [0, 1, 5], color: [1, 2, 3], error: 0.5, track: [[0, 1], [1, 3]] }],
  };
  const files = toColmapBinary(rec, f);
  const model = readColmapBinary({ cameras: files["cameras.bin"], images: files["images.bin"], points3D: files["points3D.bin"] });
  assert.equal(model.cameras.size, 1);
  const back = fromColmapModel(model, ["a.jpg", "b.jpg"], f);
  assert.deepEqual(back.camera, camera);
  assert.ok(back.images.every((im) => im.camera === undefined));
  const again = readColmapBinary(Object.fromEntries(Object.entries(toColmapBinary(back, f)).map(([k, v]) => [k.replace(".bin", ""), v])) as never);
  assert.equal(again.cameras.size, 1);
  assert.ok(again.images.every((im) => im.cameraId === 1));
});

test("pointColor skips the samples COLMAP's interpolation declines", () => {
  const f = [features(2, 0)];
  f[0].colorSamples!.fill(NaN, 0, 3);
  assert.deepEqual(pointColor(f, [[0, 0], [0, 1]]), [1, 3, 254]);
  assert.deepEqual(pointColor(f, [[0, 0]]), [0, 0, 0]);
});
