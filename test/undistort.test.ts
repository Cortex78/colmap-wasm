import { test } from "node:test";
import assert from "node:assert/strict";
import { camFromImg, imgFromCam, undistortCamera, undistortImage, undistortPoint } from "../src/undistort.ts";
import type { Camera } from "../src/types.ts";

test("undistortion of a SIMPLE_RADIAL camera", () => {
  for (const k of [-0.08, 0.05]) {
    const c: Camera = { model: "SIMPLE_RADIAL", width: 640, height: 480, focal: 500, cx: 320, cy: 240, k };
    // CamFromImg inverts ImgFromCam.
    for (const [x, y] of [[0.5, 0.5], [320, 240], [639.5, 100], [10, 470]]) {
      const a = camFromImg(c, x, y)!;
      const b = imgFromCam(c, a[0], a[1]);
      assert.ok(Math.hypot(b[0] - x, b[1] - y) < 1e-4, `round trip ${x},${y}: ${b}`);
    }
    const und = undistortCamera(c);
    assert.equal(und.model, "PINHOLE");
    // No blank pixels: every corner of the undistorted image comes from inside the distorted one.
    for (const [x, y] of [[0.5, 0.5], [und.width - 0.5, 0.5], [0.5, und.height - 0.5], [und.width - 0.5, und.height - 0.5], [und.width / 2, 0.5], [0.5, und.height / 2]]) {
      const a = camFromImg(und, x, y)!;
      const s = imgFromCam(c, a[0], a[1]);
      assert.ok(s[0] >= 0 && s[0] <= c.width && s[1] >= 0 && s[1] <= c.height, `k ${k}: corner ${x},${y} -> ${s}`);
    }
    // The principal point stays the image centre; barrel distortion (k < 0) shrinks the image.
    assert.ok(Math.abs(und.cx / und.width - 0.5) < 1e-3 && Math.abs(und.cy / und.height - 0.5) < 1e-3);
    // Barrel distortion (k < 0) spreads the frame: at the same focal length the undistorted image is larger.
    if (k < 0) assert.ok(und.width > c.width && und.height > c.height, `${und.width} x ${und.height}`);
    else assert.ok(und.width < c.width && und.height < c.height, `${und.width} x ${und.height}`);
    const p = undistortPoint(c, und, 320, 240);
    assert.ok(Math.hypot(p[0] - und.cx, p[1] - und.cy) < 1, `centre ${p}`);
    // A flat image stays flat inside.
    const src = { data: new Uint8ClampedArray(4 * c.width * c.height).fill(200), width: c.width, height: c.height };
    const out = undistortImage(src, c, und);
    assert.equal(out[4 * (Math.floor(und.height / 2) * und.width + Math.floor(und.width / 2))], 200);
  }
});
