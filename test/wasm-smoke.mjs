// Smoke test of the browser C API (native/entry/web.cc) through the Node builds
// that `npm run build:wasm` leaves in wasm-test/: colmap-node.mjs (wasm32) and,
// after `WASM64=1 npm run build:wasm`, colmap64-node.mjs (wasm64).
//
//   node test/wasm-smoke.mjs
//
// For each build: SIFT on a synthetic image; geometric verification, view-graph
// calibration and the global mapper on a synthetic scene with known cameras, with
// and without a track cap; for wasm64, an allocation past 4 GB. With BENCH=1, the
// mapper on a larger scene (cameras on a ring looking out at a cylinder of points)
// for each build, thread count and positioning solver, with Ceres' time split.

import { existsSync, readdirSync } from "node:fs";
import { positioningCost, readProblem, solvePositioningCpu, writeSolution } from "../src/positioning.ts";
import { readBundleProblem, solveBundleCpu, writeBundleSolution } from "../src/bundle-adjustment.ts";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const builds = [
  ["wasm32", "colmap-node.mjs"], ["wasm64", "colmap64-node.mjs"], ["wasm32 simd", "colmap-simd-node.mjs"], ["wasm32 sse", "colmap-sse-node.mjs"],
  ["wasm32 simd threads", "colmap-simd-mt-node.mjs"], ["wasm64 simd threads", "colmap64-simd-mt-node.mjs"],
  ["wasm32 jspi", "colmap-jspi-node.mjs"], ["wasm64 jspi", "colmap64-jspi-node.mjs"],
].filter(([, f]) => existsSync(join(root, "wasm-test", f)));
if (!builds.length) throw new Error("no build in wasm-test/: run npm run build:wasm first");

let failures = 0;
const ok = (cond, what) => {
  console.log(`${cond ? "ok  " : "FAIL"} ${what}`);
  if (!cond) failures++;
};
const at = (p) => Number(p);

// Deterministic PRNG (mulberry32) and a normal variate.
function rng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const n = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
  return { u, n };
}

const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => a.map((v) => v / Math.hypot(...a));
const mv = (R, v) => R.map((r) => dot(r, v));
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];

/** Synthetic scene: points in a cube, cameras on a ring looking at its centre (COLMAP axes: x right, y down, z forward). */
function scene(r, { cameras = 10, points = 2500, f = 600, W = 800, H = 600, noise = 0.3 } = {}) {
  const X = Array.from({ length: points }, () => [2 * r.u() - 1, 2 * r.u() - 1, 2 * r.u() - 1]);
  const cams = Array.from({ length: cameras }, (_, i) => {
    const a = (2 * Math.PI * i) / cameras, C = [4 * Math.cos(a), 4 * Math.sin(a), 0.8 * Math.sin(3 * a)];
    const z = unit(sub([0, 0, 0], C)), x = unit(cross(z, [0, 0, 1])), y = cross(z, x);
    return { C, R: [x, y, z] };
  });
  return project(r, X, cams, { f, W, H, noise });
}

/** Observations of points X in cameras, and the matches of every pair sharing 30 points or more. */
function project(r, X, cams, { f, W, H, noise }) {
  const cameras = cams.length;
  const obs = cams.map(({ C, R }) => {
    const kp = [], id = new Map();
    X.forEach((p, j) => {
      const c = mv(R, sub(p, C));
      if (c[2] <= 0.1) return;
      const u = (f * c[0]) / c[2] + W / 2 + noise * r.n(), v = (f * c[1]) / c[2] + H / 2 + noise * r.n();
      if (u < 0 || v < 0 || u >= W || v >= H) return;
      id.set(j, kp.length / 6);
      kp.push(u, v, 1, 0, 0, 1);
    });
    return { kp: new Float32Array(kp), id };
  });
  const matches = [];
  for (let a = 0; a < cameras; a++)
    for (let b = a + 1; b < cameras; b++) {
      const ab = [];
      for (const [j, ka] of obs[a].id) if (obs[b].id.has(j)) ab.push(ka, obs[b].id.get(j));
      if (ab.length >= 30) matches.push({ a, b, ab: new Uint32Array(ab) });
    }
  return { cams, obs, matches, f, W, H };
}

/** Larger scene: cameras on a ring of radius 4 looking out at points near a cylinder of radius 8. */
function ringScene(r, { cameras = 60, points = 60000, f = 600, W = 800, H = 600, noise = 0.3 } = {}) {
  const X = Array.from({ length: points }, () => {
    const a = 2 * Math.PI * r.u(), rad = 7 + 2 * r.u();
    return [rad * Math.cos(a), rad * Math.sin(a), 6 * r.u() - 3];
  });
  const cams = Array.from({ length: cameras }, (_, i) => {
    const a = (2 * Math.PI * i) / cameras, C = [4 * Math.cos(a), 4 * Math.sin(a), 0.3 * Math.sin(5 * a)];
    const z = [Math.cos(a), Math.sin(a), 0], x = unit(cross(z, [0, 0, 1])), y = cross(z, x);
    return { C, R: [x, y, z] };
  });
  return project(r, X, cams, { f, W, H, noise });
}

async function map(m, s, options = []) {
  if (m._cw_map_begin(s.W, s.H) < 0) throw new Error(m.UTF8ToString(at(m._cw_error())));
  options.forEach((v, key) => m._cw_map_option(key, v));
  s.obs.forEach(({ kp }, i) => {
    const name = at(m.stringToNewUTF8(`${i}.png`)), p = at(m._malloc(kp.byteLength));
    m.HEAPF32.set(kp, p / 4);
    if (m._cw_map_image(name, p, kp.length / 6) !== i) throw new Error("cw_map_image");
    m._free(p);
    m._free(name);
  });
  for (const { a, b, ab } of s.matches) {
    const p = at(m._malloc(ab.byteLength));
    m.HEAPU32.set(ab, p / 4);
    if (m._cw_map_matches(a, b, p, ab.length / 2) < 0) throw new Error("cw_map_matches");
    m._free(p);
  }
  const registered = await m._cw_map_run(0);  // a Promise in the JSPI builds
  if (registered < 0) throw new Error(m.UTF8ToString(at(m._cw_error())));
  const poses = m.HEAPF64.slice(at(m._cw_res_poses()) / 8, at(m._cw_res_poses()) / 8 + 13 * s.obs.length);
  const camera = m.HEAPF64.slice(at(m._cw_res_camera()) / 8, at(m._cw_res_camera()) / 8 + 3);
  const intrinsics = m.HEAPF64.slice(at(m._cw_res_intrinsics()) / 8, at(m._cw_res_intrinsics()) / 8 + 4 * s.obs.length);
  const points = m._cw_res_num_points();
  m._cw_map_end();
  // Relative rotations and scale-free camera distances against the truth.
  const est = s.cams.map((_, i) => {
    const p = poses.subarray(13 * i, 13 * i + 13);
    const R = [[p[1], p[2], p[3]], [p[4], p[5], p[6]], [p[7], p[8], p[9]]], t = [p[10], p[11], p[12]];
    return { ok: p[0] === 1, R, C: mv([0, 1, 2].map((c) => R.map((r) => r[c])), t).map((v) => -v) };
  });
  const rot = [], ratio = [];
  for (let i = 0; i < est.length; i++)
    for (let j = i + 1; j < est.length; j++) {
      if (!est[i].ok || !est[j].ok) continue;
      const rel = (A, B) => A.map((ra) => B.map((rb) => dot(ra, rb))); // A Bᵀ
      const E = rel(est[j].R, est[i].R), G = rel(s.cams[j].R, s.cams[i].R);
      const D = E.map((r) => G.map((g) => dot(r, g))); // E Gᵀ
      rot.push((Math.acos(Math.min(1, Math.max(-1, (D[0][0] + D[1][1] + D[2][2] - 1) / 2))) * 180) / Math.PI);
      ratio.push(Math.hypot(...sub(est[i].C, est[j].C)) / Math.hypot(...sub(s.cams[i].C, s.cams[j].C)));
    }
  const r0 = median(ratio);
  return { registered, points, focal: camera[0], rot: median(rot), scale: median(ratio.map((v) => Math.abs(v / r0 - 1))), poses, intrinsics };
}

const bench = process.env.BENCH === "1";
const benchScene = bench ? ringScene(rng(11)) : null;
if (bench) console.log(`bench scene: ${benchScene.cams.length} cameras, ${benchScene.matches.length} pairs, ${benchScene.obs.reduce((n, o) => n + o.kp.length / 6, 0)} observations`);
const cores = (await import("node:os")).availableParallelism();

for (const [label, file] of builds) {
  console.log(`--- ${label} (${file})`);
  const { default: createModule } = await import(pathToFileURL(join(root, "wasm-test", file)).href);
  let log = [];
  // JSPI builds: the external positioning solver, by mode: "probe" reads the problem, records its
  // initial cost and declines; "cpu" solves it with the double-precision reference.
  let mode = "probe", external = null, m = null;
  const positioningSolver = async (desc) => {
    const p = readProblem(m, desc);
    external = { initial: positioningCost(p), centres: p.centers.length / 3, points: p.points.length / 3, obs: p.scales.length };
    if (mode !== "cpu") return false;
    const trace = [];
    Object.assign(external, await solvePositioningCpu(p, (l) => {
      const m = l.match(/positioning (\d+): cost ([-+0-9.e]+), quality ([-+0-9.e]+), radius ([-+0-9.e]+), step ([-+0-9.e]+)/);
      if (m) trace.push({ cost: +m[2], quality: +m[3], radius: +m[4], step: +m[5] });
    }), { trace });
    writeSolution(m, desc, p);
    return true;
  };
  // JSPI builds: pairwise two-view estimation in a second instance of the same build (as the
  // pair workers do with the plain build), counting the tasks it served.
  let pairCalls = 0, pairTasks = 0, helper = null;
  const pairSolver = async (desc) => {
    helper ??= await createModule({ print: () => {}, printErr: () => {} });
    const H = helper, d = m.HEAPF64.slice(Number(desc) / 8, Number(desc) / 8 + 6), n = d[1];
    const no = H._cw_two_view_sizes(0), nc = H._cw_two_view_sizes(1), nr = H._cw_two_view_sizes(2);
    const opt = at(H._malloc(8 * (no + 2 * nc))), res = at(H._malloc(8 * nr));
    H.HEAPF64.set(m.HEAPF64.subarray(d[2] / 8, d[2] / 8 + no), opt / 8);
    for (let k = 0; k < n; k++) {
      const r = m.HEAPF64.slice(d[4] / 8 + 8 * k, d[4] / 8 + 8 * k + 8);
      H.HEAPF64.set(m.HEAPF64.subarray(d[3] / 8 + 2 * nc * k, d[3] / 8 + 2 * nc * (k + 1)), opt / 8 + no);
      const p1 = at(H._malloc(16 * r[1] + 8)), p2 = at(H._malloc(16 * r[3] + 8)), mm = at(H._malloc(8 * r[5] + 8)), inl = at(H._malloc(8 * r[5] + 8));
      H.HEAPF64.set(m.HEAPF64.subarray(r[0] / 8, r[0] / 8 + 2 * r[1]), p1 / 8);
      H.HEAPF64.set(m.HEAPF64.subarray(r[2] / 8, r[2] / 8 + 2 * r[3]), p2 / 8);
      H.HEAPU32.set(m.HEAPU32.subarray(r[4] / 4, r[4] / 4 + 2 * r[5]), mm / 4);
      if (H._cw_two_view(d[0], opt, opt + 8 * no, p1, r[1], p2, r[3], mm, r[5], res, inl) !== 0) throw new Error(H.UTF8ToString(at(H._cw_error())));
      const out = H.HEAPF64.slice(res / 8, res / 8 + nr);
      m.HEAPF64.set(out, r[6] / 8);
      m.HEAPU32.set(H.HEAPU32.subarray(inl / 4, inl / 4 + 2 * out[1]), r[7] / 4);
      [p1, p2, mm, inl].forEach((q) => H._free(q));
    }
    H._free(opt); H._free(res);
    pairCalls++; pairTasks += n;
    return true;
  };
  // Bundle adjustment offered to JavaScript (any build), by baMode: "probe" reads each problem's
  // sizes and declines; "shadow" also solves a copy with the double-precision reference and
  // declines (Ceres' result continues); "cpu" solves it with the reference.
  let baProblems = [], baMode = "probe";
  const baSolverSync = (desc) => {
    const d = m.HEAPF64.slice(Number(desc) / 8, Number(desc) / 8 + 36);
    const entry = { frames: d[0], cameras: d[1], points: d[2], obs: d[3], loss: d[5], iterations: d[7] };
    baProblems.push(entry);
    if (baMode === "probe") return false;
    const p = readBundleProblem(m, Number(desc));
    entry.summary = solveBundleCpu(p);
    if (baMode === "shadow") return false;
    writeBundleSolution(m, Number(desc), p, entry.summary);
    return true;
  };
  // Ceres prints its per-iteration progress (verbose) to stdout.
  m = await createModule({ print: (s) => log.push(s), printErr: (s) => log.push(s), positioningSolver, pairSolver, baSolverSync });
  const r = rng(7);

  // SIFT on 640 × 480 grey blobs.
  const W = 640, H = 480, rgb = new Uint8Array(W * H * 3).fill(128);
  for (let k = 0; k < 400; k++) {
    const cx = r.u() * W, cy = r.u() * H, s = 2 + r.u() * 10, v = r.u() < 0.5 ? 30 : 225;
    for (let y = Math.max(0, Math.floor(cy - 3 * s)); y < Math.min(H, cy + 3 * s); y++)
      for (let x = Math.max(0, Math.floor(cx - 3 * s)); x < Math.min(W, cx + 3 * s); x++) {
        const w = Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)), i = 3 * (y * W + x);
        rgb[i] = rgb[i + 1] = rgb[i + 2] = Math.round(rgb[i] * (1 - w) + v * w);
      }
  }
  const p = at(m._malloc(rgb.length));
  m.HEAPU8.set(rgb, p);
  const n = m._cw_extract(p, W, H);
  m._free(p);
  const kp = m.HEAPF32.subarray(at(m._cw_keypoints()) / 4, at(m._cw_keypoints()) / 4 + 6 * Math.max(0, n));
  ok(n > 100 && kp.every((v) => Number.isFinite(v)) && kp[0] >= 0 && kp[0] < W, `SIFT: ${n} features`);

  // Mapping a known scene, then with at most 300 tracks.
  const s = scene(r);
  for (const [what, options] of [["default", []], ["300 tracks", [300]]]) {
    const t = performance.now(), q = await map(m, s, options);
    ok(q.registered === s.cams.length, `${what}: ${q.registered} of ${s.cams.length} cameras, ${q.points} points, ${((performance.now() - t) / 1000).toFixed(1)} s`);
    ok(Math.abs(q.focal / s.f - 1) < 0.02, `${what}: focal ${q.focal.toFixed(1)} (true ${s.f})`);
    ok(q.rot < 0.5, `${what}: median relative rotation error ${q.rot.toFixed(3)} deg`);
    ok(q.scale < 0.01, `${what}: median camera distance error ${(100 * q.scale).toFixed(3)} %`);
  }

  // A SIMPLE_RADIAL camera per image, as feature_extractor makes them; then bundle adjustment
  // offered to JavaScript and declined: the same poses as Ceres alone.
  {
    const q = await map(m, s, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    const focal = [], k = [];
    for (let i = 0; i < s.obs.length; i++) if (q.poses[13 * i] === 1) { focal.push(Math.abs(q.intrinsics[4 * i] / s.f - 1)); k.push(Math.abs(q.intrinsics[4 * i + 3])); }
    ok(q.registered === s.cams.length && Math.max(...focal) < 0.03 && Math.max(...k) < 0.05 && q.rot < 0.5,
      `camera per image: ${q.registered} cameras, focal within ${(100 * Math.max(...focal)).toFixed(2)} %, |k| <= ${Math.max(...k).toExponential(1)}, rot ${q.rot.toFixed(3)} deg`);
    const base = await map(m, s, []);
    baProblems = [];
    const probed = await map(m, s, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    const sizes = baProblems.map((p) => `${p.frames}/${p.points}/${p.obs}`).join(", ");
    // Threaded Ceres sums in a varying order: the same poses to rounding there, bit for bit elsewhere.
    const threaded = label.includes("threads");
    const same = threaded
      ? probed.registered === base.registered && Math.abs(probed.rot - base.rot) < 0.01 && Math.abs(probed.scale - base.scale) < 1e-3
      : probed.poses.every((v, i) => v === base.poses[i]) && probed.points === base.points;
    ok(baProblems.length >= 2 && same,
      `bundle adjustment offered and declined: ${baProblems.length} problems (frames/points/observations ${sizes}), the same poses${threaded ? " (to rounding)" : ""}`);
    // Each problem solved in JavaScript beside Ceres (which continues): Ceres' brief reports
    // (verbose) against the reference's summaries.
    log = []; baProblems = []; baMode = "shadow";
    await map(m, s, [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const reports = [];
    for (let i = 0; i < log.length; i++) if (/Bundle adjustment report/.test(log[i])) {
      const block = log.slice(i, i + 12).join("\n");
      const num = (what) => Number((block.match(new RegExp(`${what} : ([-+0-9.e]+)`)) ?? [])[1]);
      reports.push({ residuals: num("Residuals"), iterations: num("Iterations"), initial: num("Initial cost"), final: num("Final cost"), termination: (block.match(/Termination : (\w+)/) ?? [])[1] });
    }
    const rows = baProblems.map((b, i) => {
      const c = reports[i] ?? {}, js = b.summary;
      const rms = (v) => Math.sqrt(v / js.residuals);
      return { c, js, init: rms(js.initialCost), fin: rms(js.finalCost) };
    });
    console.log(`bundle adjustment, Ceres | JavaScript reference:\n  ${rows.map(({ c, js, init, fin }) =>
      `${c.residuals} residuals: initial ${c.initial} | ${init.toPrecision(6)}, final ${c.final} | ${fin.toPrecision(6)}, iterations ${c.iterations} | ${js.iterations + 1}, ${c.termination} | ${js.message}`).join("\n  ")}`);
    const agree = rows.length > 0 && rows.length === reports.length && rows.every(({ c, js, init, fin }) =>
      c.residuals === js.residuals && Math.abs(init / c.initial - 1) < 1e-5 && Math.abs(fin / c.final - 1) < 1e-4);
    ok(agree, `bundle adjustment: ${rows.length} problems solved in JavaScript, the costs of Ceres' reports (${reports.length} reports)`);
    // The reference's solutions used: poses as accurate as Ceres'.
    baMode = "cpu";
    const solved = await map(m, s, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    ok(solved.registered === base.registered && solved.rot < 2 * base.rot + 0.01 && solved.scale < 2 * base.scale + 1e-4,
      `bundle adjustment in JavaScript: ${solved.registered} cameras, rot ${solved.rot.toFixed(4)} deg (Ceres ${base.rot.toFixed(4)}), distance ${(100 * solved.scale).toFixed(4)} % (Ceres ${(100 * base.scale).toFixed(4)} %), ${solved.points} points (Ceres ${base.points})`);
    baMode = "probe";
  }

  if (label.includes("jspi")) {
    // Ceres' brief report of the positioning solve: initial and final cost.
    const ceres = () => {
      const at = log.findIndex((l) => /Solving the global positioner problem$/.test(l.trim()));
      const line = log.slice(at).find((l) => /Initial cost/.test(l)) ?? "";
      const num = (what) => Number((line.match(new RegExp(`${what}: ([-+0-9.e]+)`)) ?? [])[1]);
      return { initial: num("Initial cost"), final: num("Final cost") };
    };
    for (const [what, sc] of [["small scene", s], ...(bench ? [["bench scene", benchScene]] : [])]) {
      log = []; external = null;
      let t = performance.now();
      const base = await map(m, sc, [0, 0, 0, 0, 0, 0, 0, 0, 0]);
      const tCeres = (performance.now() - t) / 1000, cr = ceres();
      log = []; external = null; mode = "probe";
      const probed = await map(m, sc, [0, 0, 0, 0, 0, 0, 0, 0, 1]);
      ok(external !== null, `${what}: problem offered to the external solver (${external?.centres} centres, ${external?.points} points, ${external?.obs} observations)`);
      ok(probed.poses.every((v, i) => v === base.poses[i]), `${what}: declined, the same poses as Ceres alone`);
      // Verification and calibration's relative poses in another instance: the same poses, bit for bit.
      pairCalls = 0; pairTasks = 0;
      const paired = await map(m, sc, [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
      ok(pairCalls >= 2 && paired.poses.every((v, i) => v === base.poses[i]) && paired.points === base.points,
        `${what}: two-view estimation in a second instance (${pairCalls} calls, ${pairTasks} pairs), the same poses and ${paired.points} points`);
      // Ceres' report prints 7 significant digits.
      const rel = Math.abs(external.initial / cr.initial - 1);
      ok(rel < 1e-6, `${what}: initial cost ${external.initial} in JavaScript, ${cr.initial} in Ceres (relative difference ${rel.toExponential(2)}, at the report's precision)`);
      log = []; external = null; mode = "cpu";
      t = performance.now();
      const solved = await map(m, sc, [0, 0, 0, 0, 0, 0, 0, 0, 1]);
      const refTrace = external.trace ?? [];
      // Ceres' iterations (verbose), beside the reference's, until they part.
      log = []; mode = "probe";
      await map(m, sc, [0, 0, 0, 0, 0, 1, 0, 0, 0]);
      const at = log.findIndex((l) => /Solving the global positioner problem$/.test(l.trim()));
      const ceresTrace = log.slice(at).filter((l) => /^\s*\d+\s+[-+0-9.e]+\s+[-+0-9.e]+/.test(l)).map((l) => l.trim().split(/\s+/));
      const rows = [];
      for (let it = 0; it < Math.min(40, ceresTrace.length); it++) {
        const c = ceresTrace[it], r = it > 0 ? refTrace[it - 1] : null;
        rows.push(`${c[0]}: Ceres cost ${c[1]} ratio ${c[5]} radius ${c[6]} ls ${c[7]} | reference ${r ? `${r.cost.toExponential(6)} ratio ${r.quality.toExponential(2)} radius ${r.radius.toExponential(2)} step ${r.step}` : "-"}`);
      }
      console.log(`${what}: iterations, Ceres | reference\n  ${rows.join("\n  ")}`);
      const tCpu = (performance.now() - t) / 1000;
      mode = "probe";
      ok(solved.registered === base.registered && solved.rot < 2 * base.rot + 0.01 && solved.scale < 2 * base.scale + 1e-4,
        `${what}: CPU reference solver: ${solved.registered} cameras, rot ${solved.rot.toFixed(4)} deg (Ceres ${base.rot.toFixed(4)}), ` +
        `dist ${(100 * solved.scale).toFixed(4)} % (Ceres ${(100 * base.scale).toFixed(4)} %)`);
      // Informational: on a run that stops at the iteration limit the two trajectories part (trace above).
      console.log(
        `info ${what}: positioning cost ${external.initialCost} -> ${external.finalCost} in ${external.iterations} iterations (${external.termination}); ` +
        `Ceres ${cr.initial} -> ${cr.final}; mapper ${tCpu.toFixed(1)} s against ${tCeres.toFixed(1)} s`);
    }
  }

  if (bench) {
    // Keys as web.cc MapOption: 5 verbose, 6 threads, 7 positioning solver.
    const threaded = label.includes("threads");
    const runs = threaded
      ? [[1, 0], [2, 0], [cores, 0], [cores, 2], [cores, 3]]
      : [[1, 0], [1, 2], [1, 3]];
    for (const [threads, solver] of runs) {
      log = [];
      const t = performance.now();
      let q;
      try { q = await map(m, benchScene, [0, 0, 0, 0, 0, 1, threads, solver]); }
      catch (e) {
        ok(false, `bench ${label}: ${threads} thread(s), solver ${solver}: ${e.message}; wasm memory ${(m.HEAPU8.length / 2 ** 20).toFixed(0)} MB; last log lines:\n  ${log.slice(-15).join("\n  ")}`);
        break;
      }
      const s = ((performance.now() - t) / 1000).toFixed(1);
      // Ceres FullReport lines of the positioning solve (the first full report after "global positioner").
      const at = log.findIndex((l) => /Solving the global positioner/.test(l));
      const report = log.slice(at), times = report.slice(report.findIndex((l) => l.includes("Time (in seconds)")));
      const num = (lines, what) => ((lines.find((l) => l.includes(what)) ?? "").match(/([\d.]+)(?:\s+\(\d+\))?\s*$/) ?? [])[1] ?? "?";
      const time = (what) => num(what.includes("steps") ? report : times, what);
      const stage = (what) => (log.find((l) => l.includes(what)) ?? "").replace(/^.*\] /, "").trim();
      console.log(`bench ${label}: ${threads} thread(s), solver ${["sparse_schur", "sparse_schur", "iterative_schur", "cgnr"][solver]}: ` +
        `${q.registered}/${benchScene.cams.length} cameras, rot ${q.rot.toFixed(3)} deg, dist ${(100 * q.scale).toFixed(3)} %, total ${s} s; ` +
        `positioning: Jacobian ${time("Jacobian & residual evaluation")} s, linear solver ${time("Linear solver  ")} s, total ${time("Total  ")} s, ` +
        `iterations ${time("Successful steps")}+${time("Unsuccessful steps")}; ${stage("geometric verification in")}; ` +
        `wasm memory ${(m.HEAPU8.length / 2 ** 20).toFixed(0)} MB`);
    }
  }

  if (label === "wasm64") {
    // Past the 4 GB of wasm32: 5 GiB in one block, written at both ends.
    const size = 5 * 2 ** 30, big = at(m._malloc(size));
    ok(big > 0, `malloc of 5 GiB at ${big}`);
    if (big > 0) {
      m.HEAPU8[big] = 1;
      m.HEAPU8[big + size - 1] = 2;
      ok(m.HEAPU8.length > 4 * 2 ** 30 && m.HEAPU8[big + size - 1] === 2, `memory ${(m.HEAPU8.length / 2 ** 30).toFixed(1)} GiB`);
      m._free(big);
    }
  }
}
// GLOMAP 1.2.0 (GLOMAP=1 builds): the verified database of the COLMAP build of the same width,
// with a SIMPLE_RADIAL camera per image as feature_extractor makes them, through `glomap mapper`.
const glomaps = (existsSync(join(root, "wasm-test")) ? readdirSync(join(root, "wasm-test")) : [])
  .filter((f) => /^glomap.*-node\.mjs$/.test(f))
  .map((g) => [g.replace("-node.mjs", ""), g, g.replace(/^glomap/, "colmap")])
  .filter(([, , c]) => existsSync(join(root, "wasm-test", c)));
for (const [label, gfile, cfile] of glomaps) {
  console.log(`--- ${label} (${gfile})`);
  const { default: createColmap } = await import(pathToFileURL(join(root, "wasm-test", cfile)).href);
  const { default: createGlomap } = await import(pathToFileURL(join(root, "wasm-test", gfile)).href);
  const glog = [];
  const m = await createColmap({ print: () => {}, printErr: () => {} });
  const g = await createGlomap({ print: (l) => glog.push(l), printErr: (l) => glog.push(l) });
  const s = scene(rng(7));
  // Verification only, then the database's bytes.
  if (m._cw_map_begin(s.W, s.H) < 0) throw new Error("cw_map_begin");
  m._cw_map_option(11, 1);  // a SIMPLE_RADIAL camera per image
  m._cw_map_option(12, 1);  // stop after verification
  s.obs.forEach(({ kp }, i) => {
    const name = at(m.stringToNewUTF8(`${i}.png`)), p = at(m._malloc(kp.byteLength));
    m.HEAPF32.set(kp, p / 4);
    m._cw_map_image(name, p, kp.length / 6);
    m._free(p); m._free(name);
  });
  for (const { a, b, ab } of s.matches) {
    const p = at(m._malloc(ab.byteLength));
    m.HEAPU32.set(ab, p / 4);
    m._cw_map_matches(a, b, p, ab.length / 2);
    m._free(p);
  }
  await m._cw_map_run(0);
  const db = m.HEAPU8.slice(at(m._cw_map_db()), at(m._cw_map_db()) + m._cw_map_db_size());
  m._cw_map_end();
  ok(db.length > 1000 && new TextDecoder().decode(db.subarray(0, 15)) === "SQLite format 3", `verification only: database of ${db.length} bytes`);
  const dp = at(g._malloc(db.length));
  g.HEAPU8.set(db, dp);
  const t = performance.now();
  const registered = await g._gl_run(dp, db.length);
  g._free(dp);
  if (registered < 0) console.log(glog.slice(-20).join("\n"));
  const file = (i) => g.HEAPU8.slice(at(g._gl_res_file(i)), at(g._gl_res_file(i)) + g._gl_res_file_size(i));
  const [cams, imgs, pts] = [0, 1, 2].map(file);
  // images.bin: id, qvec (w, x, y, z), tvec, camera id, name, points2D.
  const posesOf = (bin) => {
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength), n = Number(dv.getBigUint64(0, true)), out = new Map();
    for (let k = 0, o = 8; k < n; k++) {
      const q = [0, 1, 2, 3].map((i) => dv.getFloat64(o + 4 + 8 * i, true)), tv = [0, 1, 2].map((i) => dv.getFloat64(o + 36 + 8 * i, true));
      o += 64; let e = o; while (bin[e] !== 0) e++;
      const name = new TextDecoder().decode(bin.subarray(o, e)); o = e + 1;
      o += 8 + 24 * Number(dv.getBigUint64(o, true));
      const [w, x, y, z] = q;
      const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
      out.set(Number(name.split(".")[0]), { R, C: mv([0, 1, 2].map((c) => R.map((r) => r[c])), tv).map((v) => -v) });
    }
    return out;
  };
  const est = posesOf(imgs);
  const poseDiff = (A, B) => {
    let dr = 0, dp = 0;
    for (const [i, a] of A) {
      const b = B.get(i);
      if (!b) return [Infinity, Infinity];
      let tr = 0;
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += a.R[r][c] * b.R[r][c];
      dr = Math.max(dr, (Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180) / Math.PI);
      dp = Math.max(dp, Math.hypot(...sub(a.C, b.C)));
    }
    return [dr, dp];
  };
  const rot = [], ratio = [];
  for (let i = 0; i < s.cams.length; i++) for (let j = i + 1; j < s.cams.length; j++) {
    const a = est.get(i), b = est.get(j);
    if (!a || !b) continue;
    const rel = (A, B) => A.map((ra) => B.map((rb) => dot(ra, rb)));
    const E = rel(b.R, a.R), G = rel(s.cams[j].R, s.cams[i].R), D = E.map((r) => G.map((gg) => dot(r, gg)));
    rot.push((Math.acos(Math.min(1, Math.max(-1, (D[0][0] + D[1][1] + D[2][2] - 1) / 2))) * 180) / Math.PI);
    ratio.push(Math.hypot(...sub(a.C, b.C)) / Math.hypot(...sub(s.cams[i].C, s.cams[j].C)));
  }
  const r0 = median(ratio), scaleErr = median(ratio.map((v) => Math.abs(v / r0 - 1)));
  const npts = Number(new DataView(pts.buffer).getBigUint64(0, true)), ncams = Number(new DataView(cams.buffer).getBigUint64(0, true));
  ok(registered === s.cams.length && est.size === s.cams.length && median(rot) < 0.5 && scaleErr < 0.01 && npts > 1000 && ncams === s.cams.length,
    `glomap mapper: ${registered} of ${s.cams.length} registered, ${ncams} cameras, ${npts} points, rotation median ${median(rot).toFixed(3)} deg, distance ${(100 * scaleErr).toFixed(3)} %, ${((performance.now() - t) / 1000).toFixed(1)} s`);
  g._gl_end();

  // The relative poses outside (option 1, Module.relposeSolver), here each pair through gl_relpose of
  // another instance as the browser's workers do: the same model, byte for byte.
  const helper = await createGlomap({ print: () => {}, printErr: () => {} });
  let main = null, handed = 0;
  const g2 = await createGlomap({
    print: () => {}, printErr: () => {},
    relposeSolver: async (desc) => {
      const d = main.HEAPF64.slice(desc / 8, desc / 8 + 6), [camN, imgN, pairN, resN] = [0, 1, 2, 3].map((k) => helper._gl_relpose_sizes(k));
      const imgs = main.HEAPF64.slice(d[2] / 8, d[2] / 8 + imgN * d[1]), pairs = main.HEAPF64.slice(d[3] / 8, d[3] / 8 + pairN * d[0]);
      const cam = at(helper._malloc(16 * camN)), out = at(helper._malloc(8 * resN));
      for (let k = 0; k < d[0]; k++) {
        const [i1, i2, addr, n] = pairs.subarray(pairN * k, pairN * k + 4);
        const f = (i) => main.HEAPF64.subarray(imgs[imgN * i] / 8, imgs[imgN * i] / 8 + 2 * imgs[imgN * i + 1]);
        const mt = main.HEAP32.subarray(addr / 4, addr / 4 + 2 * n), f1 = f(i1), f2 = f(i2);
        const p = at(helper._malloc(32 * n + 16));
        for (let i = 0; i < n; i++) {
          helper.HEAPF64.set([f1[2 * mt[i]], f1[2 * mt[i] + 1]], p / 8 + 2 * i);
          helper.HEAPF64.set([f2[2 * mt[n + i]], f2[2 * mt[n + i] + 1]], p / 8 + 2 * n + 2 * i);
        }
        helper.HEAPF64.set(imgs.subarray(imgN * i1 + 2, imgN * i1 + 2 + camN), cam / 8);
        helper.HEAPF64.set(imgs.subarray(imgN * i2 + 2, imgN * i2 + 2 + camN), cam / 8 + camN);
        helper._gl_relpose(cam, p, p + 16 * n, n, out);
        main.HEAPF64.set(helper.HEAPF64.subarray(out / 8, out / 8 + resN), d[4] / 8 + resN * k);
        helper._free(p);
        handed++;
      }
      return true;
    },
  });
  main = g2;
  const dp2 = at(g2._malloc(db.length));
  g2.HEAPU8.set(db, dp2);
  g2._gl_option(1, 2);
  const registered2 = await g2._gl_run(dp2, db.length);
  g2._free(dp2);
  // The relative poses are the same; the model may differ in the last bits, as Ceres orders the
  // parameter blocks of a Schur group by address and the hand-over allocates.
  const file2 = (i) => g2.HEAPU8.slice(at(g2._gl_res_file(i)), at(g2._gl_res_file(i)) + g2._gl_res_file_size(i));
  const same = [0, 1, 2].every((i) => { const b = file2(i), a = [cams, imgs, pts][i]; return b.length === a.length && b.every((v, k) => v === a[k]); });
  const [dRot2, dPos2] = poseDiff(est, posesOf(file2(1)));
  const npts2 = Number(new DataView(file2(2).buffer).getBigUint64(0, true));
  ok(registered2 === registered && handed > 0 && npts2 === npts && dRot2 < 1e-5 && dPos2 < 1e-5,
    `relative poses through gl_relpose (${handed} pairs): ${same ? "the same model files" : `the same points, poses within ${dRot2.toExponential(2)} deg and ${dPos2.toExponential(2)}`}`);
  g2._gl_end();

  // Global positioning and bundle adjustment outside Ceres (options 2 and 3), through the
  // descriptors the browser's solvers read, solved by the double-precision references here.
  let main3 = null;
  const solved = { gp: [], ba: [] };
  const g3 = await createGlomap({
    print: () => {}, printErr: () => {},
    positioningSolver: async (desc) => {
      const p = readProblem(main3, desc), r = await solvePositioningCpu(p);
      writeSolution(main3, desc, p);
      solved.gp.push(`${r.iterations} it ${r.termination}`);
      return true;
    },
    baSolver: async (desc) => {
      const p = readBundleProblem(main3, desc), r = solveBundleCpu(p);
      if (r.termination === 2 || !Number.isFinite(r.finalCost)) return false;
      writeBundleSolution(main3, desc, p, r);
      solved.ba.push(r.iterations);
      return true;
    },
  });
  main3 = g3;
  const dp3 = at(g3._malloc(db.length));
  g3.HEAPU8.set(db, dp3);
  g3._gl_option(2, 2);
  g3._gl_option(3, 2);
  const registered3 = await g3._gl_run(dp3, db.length);
  g3._free(dp3);
  const imgs3 = g3.HEAPU8.slice(at(g3._gl_res_file(1)), at(g3._gl_res_file(1)) + g3._gl_res_file_size(1));
  const [dRot, dPos] = poseDiff(est, posesOf(imgs3));
  ok(registered3 === registered && solved.gp.length === 1 && solved.ba.length > 0 && dRot < 1e-4 && dPos < 1e-4,
    `positioning (${solved.gp.join(", ")}) and ${solved.ba.length} bundle adjustments outside Ceres: largest difference ${dRot.toExponential(2)} deg, centre ${dPos.toExponential(2)}`);
  g3._gl_end();
}

if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log("all checks passed");
process.exit(0);  // the threaded builds keep their workers alive
