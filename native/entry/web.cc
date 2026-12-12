// Browser entry (src/worker.ts): a C API over COLMAP's CPU SIFT extraction and
// the geometric verification + view-graph calibration + global mapper
// pipeline, on an in-memory database. Matching happens outside (WebGPU,
// src/sift-matcher.ts). Single-threaded; results stay valid until the next
// call of the same group.
#include "colmap/controllers/global_pipeline.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/estimators/view_graph_calibration.h"
#include "colmap/feature/extractor.h"
#include "colmap/feature/sift.h"
#include "colmap/math/random.h"
#include "colmap/scene/database.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_manager.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/logging.h"
#include "colmap/util/threading.h"
#include "colmap/util/timer.h"

#include <emscripten/emscripten.h>

#include <algorithm>
#include <thread>
#include <cstdio>
#include <iterator>
#include <unordered_map>

using namespace colmap;

namespace {

std::string g_error;

template <typename F>
int Guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    g_error = e.what();
    std::fprintf(stderr, "error: %s\n", e.what());
    return -1;
  }
}

void InitLogging() {
  static bool done = false;
  if (done) return;
  google::InitGoogleLogging("colmap");
  FLAGS_logtostderr = true;
  done = true;
}

// --- extraction
std::unique_ptr<FeatureExtractor> g_extractor;
std::vector<float> g_keypoints;  // n × 6: x, y, a11, a12, a21, a22
FeatureDescriptors g_descriptors;

// --- mapping
std::shared_ptr<Database> g_db;
int g_width = 0, g_height = 0;
Camera g_camera;                                   // the shared camera, once created
rig_t g_rig_id = kInvalidRigId;                    // its rig
std::unordered_map<image_t, Camera> g_image_camera;  // each image's camera, for verification
std::vector<double> g_intrinsics;                  // by input index: f, cx, cy, k
std::vector<uint8_t> g_db_bytes;                   // the database after verification (kVerifyOnly)
std::vector<image_t> g_image_ids;  // by input index
std::vector<double> g_poses;       // by input index: registered, R (row-major), t
std::vector<double> g_points;      // x, y, z, error
std::vector<int32_t> g_tracks;     // per point: length, then (input index, keypoint) pairs
double g_camera_params[3];

// Global mapper options set with cw_map_option between cw_map_begin and
// cw_map_run; a value <= 0 keeps COLMAP's default.
enum MapOption : int {
  kKeepMaxNumTracks = 0,              // GlobalMapperOptions::keep_max_num_tracks
  kTrackRequiredTracksPerView = 1,    // GlobalMapperOptions::track_required_tracks_per_view
  kPositioningMaxNumIterations = 2,   // global_positioning.solver_options.max_num_iterations
  kBundleAdjustmentNumIterations = 3, // GlobalMapperOptions::ba_num_iterations
  kPositioningOrdering = 4,           // > 0: the positioner's custom Schur ordering, as without a seed
  kVerbose = 5,                       // > 0: Ceres full reports (time per stage) in the log
  kNumThreads = 6,                    // threads for verification and the mapper (threaded builds)
  kPositioningSolver = 7,             // 1 SPARSE_SCHUR, 2 ITERATIVE_SCHUR, 3 CGNR, 4 SPARSE_NORMAL_CHOLESKY
  kPositioningExternal = 8,           // > 0: offer the positioning problem to Module.positioningSolver (JSPI builds)
  kPairWorkers = 9,                   // > 0: offer pairwise two-view estimation to Module.pairSolver (JSPI builds)
  kBundleAdjustmentExternal = 10,     // > 0: offer bundle adjustment problems to Module.baSolver[Sync]
  kCameraModel = 11,                  // set before cw_map_image: 0 one SIMPLE_PINHOLE camera, 1 a SIMPLE_RADIAL
                                      // camera per image (feature_extractor's default), 2 one SIMPLE_RADIAL
                                      // camera, 3 a SIMPLE_PINHOLE camera per image
  kVerifyOnly = 12,                   // > 0: cw_map_run stops after geometric verification and keeps the
                                      // database's bytes for cw_map_db (for GLOMAP, glomap.mjs)
  kNumMapOptions = 13,
};

double g_map_options[kNumMapOptions];
// Threads: the cw_map_option value, else the cores up to 16 (the worker pool is sized for
// 16; Garden maps no faster on 32 than on 16), else 1 without pthreads.
int Threads() {
#ifdef __EMSCRIPTEN_PTHREADS__
  const int cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int fallback = std::min(16, cores);
#else
  const int fallback = 1;
#endif
  return g_map_options[kNumThreads] > 0 ? static_cast<int>(g_map_options[kNumThreads]) : fallback;
}

// --- two-view estimation in other workers: options, cameras and results as doubles, so that
// another instance of this module (cw_two_view) computes exactly what this one would.
constexpr int kTwoViewOptionValues = 24;
constexpr int kCameraValues = 24;   // model, width, height, prior focal, number of params, params
constexpr int kTwoViewResultValues = 48 + 2 * kCameraValues;

void PackTwoViewOptions(const TwoViewGeometryOptions& o, double* v) {
  const RANSACOptions& r = o.ransac_options;
  const double values[kTwoViewOptionValues] = {
      static_cast<double>(o.min_num_inliers), o.min_inlier_ratio, o.min_E_F_inlier_ratio, o.max_H_inlier_ratio,
      o.watermark_min_inlier_ratio, o.watermark_border_size, static_cast<double>(o.detect_watermark),
      static_cast<double>(o.multiple_ignore_watermark), o.watermark_detection_max_error,
      static_cast<double>(o.filter_stationary_matches), o.stationary_matches_max_error,
      static_cast<double>(o.force_H_use), static_cast<double>(o.use_degensac),
      static_cast<double>(o.use_sampson_refinement), static_cast<double>(o.compute_relative_pose),
      static_cast<double>(o.multiple_models), r.max_error, r.min_inlier_ratio, r.confidence,
      r.dyn_num_trials_multiplier, static_cast<double>(r.min_num_trials), static_cast<double>(r.max_num_trials),
      static_cast<double>(r.random_seed), static_cast<double>(r.num_threads)};
  std::copy(std::begin(values), std::end(values), v);
}

TwoViewGeometryOptions UnpackTwoViewOptions(const double* v) {
  TwoViewGeometryOptions o;
  o.min_num_inliers = static_cast<int>(v[0]);
  o.min_inlier_ratio = v[1];
  o.min_E_F_inlier_ratio = v[2];
  o.max_H_inlier_ratio = v[3];
  o.watermark_min_inlier_ratio = v[4];
  o.watermark_border_size = v[5];
  o.detect_watermark = v[6] != 0;
  o.multiple_ignore_watermark = v[7] != 0;
  o.watermark_detection_max_error = v[8];
  o.filter_stationary_matches = v[9] != 0;
  o.stationary_matches_max_error = v[10];
  o.force_H_use = v[11] != 0;
  o.use_degensac = v[12] != 0;
  o.use_sampson_refinement = v[13] != 0;
  o.compute_relative_pose = v[14] != 0;
  o.multiple_models = v[15] != 0;
  RANSACOptions& r = o.ransac_options;
  r.max_error = v[16];
  r.min_inlier_ratio = v[17];
  r.confidence = v[18];
  r.dyn_num_trials_multiplier = v[19];
  r.min_num_trials = static_cast<int>(v[20]);
  r.max_num_trials = static_cast<int>(v[21]);
  r.random_seed = static_cast<int>(v[22]);
  r.num_threads = static_cast<int>(v[23]);
  return o;
}

void PackCamera(const Camera& c, double* v) {
  THROW_CHECK_LE(c.params.size(), static_cast<size_t>(kCameraValues - 5));
  std::fill(v, v + kCameraValues, 0.0);
  v[0] = static_cast<double>(static_cast<int>(c.model_id));
  v[1] = static_cast<double>(c.width);
  v[2] = static_cast<double>(c.height);
  v[3] = c.has_prior_focal_length ? 1 : 0;
  v[4] = static_cast<double>(c.params.size());
  std::copy(c.params.begin(), c.params.end(), v + 5);
}

Camera UnpackCamera(const double* v) {
  Camera c;
  c.model_id = static_cast<CameraModelId>(static_cast<int>(v[0]));
  c.width = static_cast<size_t>(v[1]);
  c.height = static_cast<size_t>(v[2]);
  c.has_prior_focal_length = v[3] != 0;
  c.params.assign(v + 5, v + 5 + static_cast<int>(v[4]));
  return c;
}

// Result: config, number of inliers, presence flags (E, F, H, pose, camera1, camera2), E, F, H
// (row-major), rotation (x, y, z, w), translation, triangulation angle, camera1, camera2.
void PackTwoViewGeometry(const TwoViewGeometry& g, double* v, uint32_t* inliers) {
  std::fill(v, v + kTwoViewResultValues, 0.0);
  v[0] = g.config;
  v[1] = static_cast<double>(g.inlier_matches.size());
  const auto mat = [&](const std::optional<Eigen::Matrix3d>& m, int flag, int at) {
    if (!m) return;
    v[flag] = 1;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) v[at + 3 * r + c] = (*m)(r, c);
  };
  mat(g.E, 2, 8);
  mat(g.F, 3, 17);
  mat(g.H, 4, 26);
  if (g.cam2_from_cam1) {
    v[5] = 1;
    const Eigen::Quaterniond q(g.cam2_from_cam1->rotation());
    v[35] = q.x(); v[36] = q.y(); v[37] = q.z(); v[38] = q.w();
    for (int k = 0; k < 3; ++k) v[39 + k] = g.cam2_from_cam1->translation()(k);
  }
  v[42] = g.tri_angle;
  if (g.camera1) { v[6] = 1; PackCamera(*g.camera1, v + 48); }
  if (g.camera2) { v[7] = 1; PackCamera(*g.camera2, v + 48 + kCameraValues); }
  for (size_t i = 0; i < g.inlier_matches.size(); ++i) {
    inliers[2 * i] = g.inlier_matches[i].point2D_idx1;
    inliers[2 * i + 1] = g.inlier_matches[i].point2D_idx2;
  }
}

TwoViewGeometry UnpackTwoViewGeometry(const double* v, const uint32_t* inliers) {
  TwoViewGeometry g;
  g.config = static_cast<int>(v[0]);
  const auto mat = [&](int flag, int at) -> std::optional<Eigen::Matrix3d> {
    if (v[flag] == 0) return std::nullopt;
    Eigen::Matrix3d m;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) m(r, c) = v[at + 3 * r + c];
    return m;
  };
  g.E = mat(2, 8);
  g.F = mat(3, 17);
  g.H = mat(4, 26);
  if (v[5] != 0) {
    g.cam2_from_cam1 = Rigid3d(Eigen::Quaterniond(v[38], v[35], v[36], v[37]), Eigen::Vector3d(v[39], v[40], v[41]));
  }
  g.tri_angle = v[42];
  if (v[6] != 0) g.camera1 = UnpackCamera(v + 48);
  if (v[7] != 0) g.camera2 = UnpackCamera(v + 48 + kCameraValues);
  g.inlier_matches.resize(static_cast<size_t>(v[1]));
  for (size_t i = 0; i < g.inlier_matches.size(); ++i) {
    g.inlier_matches[i].point2D_idx1 = inliers[2 * i];
    g.inlier_matches[i].point2D_idx2 = inliers[2 * i + 1];
  }
  return g;
}

TwoViewGeometry EstimateTwoView(bool calibrated, const Camera& camera1, const std::vector<Eigen::Vector2d>& points1,
                                const Camera& camera2, const std::vector<Eigen::Vector2d>& points2,
                                const FeatureMatches& matches, const TwoViewGeometryOptions& options) {
  return calibrated ? EstimateCalibratedTwoViewGeometry(camera1, points1, camera2, points2, matches, options)
                    : EstimateTwoViewGeometry(camera1, points1, camera2, points2, matches, options);
}

// Offers a bundle adjustment problem to Module.baSolver(descriptor), suspending wasm while it
// runs (JSPI builds), or to Module.baSolverSync(descriptor), which solves it before returning
// (any build); 1 if it solved the problem. The descriptor (kBundleAdjustmentDescriptor
// doubles) holds the sizes, the loss and solver options, the addresses of the arrays of
// BundleAdjustmentProblem, then four slots the solver fills: termination, initial cost, final
// cost, iterations.
constexpr int kBundleAdjustmentDescriptor = 36;

#ifdef COLMAP_WASM_JSPI
EM_ASYNC_JS(int, cw_ba_js, (double* desc), {
  const solver = Module["baSolver"] ?? Module["baSolverSync"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});
#else
EM_JS(int, cw_ba_js, (double* desc), {
  const solver = Module["baSolverSync"];
  if (!solver) return 0;
  return solver(Number(desc)) ? 1 : 0;
});
#endif

bool AdjustExternally(BundleAdjustmentProblem& p) {
  const auto addr = [](const void* ptr) { return static_cast<double>(reinterpret_cast<uintptr_t>(ptr)); };
  const auto num = [](size_t n) { return static_cast<double>(n); };
  double desc[kBundleAdjustmentDescriptor] = {
      num(p.frame_mode.size()), num(p.camera_model.size()), num(p.point_constant.size()), num(p.obs_point.size()),
      num(p.camera_params.size()), static_cast<double>(p.loss_type), p.loss_scale,
      static_cast<double>(p.max_num_iterations), p.function_tolerance, p.gradient_tolerance, p.parameter_tolerance,
      static_cast<double>(p.max_num_consecutive_invalid_steps), p.initial_trust_region_radius,
      p.max_trust_region_radius, p.min_trust_region_radius, p.min_relative_decrease, p.min_lm_diagonal,
      p.max_lm_diagonal, p.jacobi_scaling ? 1.0 : 0.0,
      addr(p.frames.data()), addr(p.frame_mode.data()), addr(p.frame_fixed_translation.data()),
      addr(p.camera_model.data()), addr(p.camera_offset.data()), addr(p.camera_params.data()),
      addr(p.camera_variable.data()), addr(p.points.data()), addr(p.point_constant.data()),
      addr(p.obs_frame.data()), addr(p.obs_camera.data()), addr(p.obs_point.data()), addr(p.obs_xy.data()),
      -1, 0, 0, 0};
  if (cw_ba_js(desc) != 1) return false;
  p.termination = static_cast<BundleAdjustmentTerminationType>(static_cast<int>(desc[32]));
  p.initial_cost = desc[33];
  p.final_cost = desc[34];
  p.iterations = static_cast<int>(desc[35]);
  return true;
}

#ifdef COLMAP_WASM_JSPI
// Offers pairwise two-view estimation to Module.pairSolver(descriptor), which runs it in other
// workers (each with its own instance of this module, cw_two_view) while wasm is suspended. The
// descriptor holds doubles: calibrated, tasks, then the addresses of the packed options, the
// per-task camera pairs (2 × kCameraValues), the per-task records (points1, n1, points2, n2,
// matches, number of matches, results, inliers), as addresses and counts.
EM_ASYNC_JS(int, cw_pairs_js, (const double* desc), {
  const solver = Module["pairSolver"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});

bool EstimatePairsExternally(bool calibrated, const TwoViewGeometryOptions& options,
                             std::vector<TwoViewEstimationTask>& tasks) {
  if (g_map_options[kPairWorkers] <= 0 || tasks.empty()) return false;
  const auto addr = [](const void* ptr) { return static_cast<double>(reinterpret_cast<uintptr_t>(ptr)); };
  const size_t n = tasks.size();
  std::vector<double> packed_options(kTwoViewOptionValues), cameras(2 * kCameraValues * n), records(8 * n);
  std::vector<double> results(kTwoViewResultValues * n);
  std::vector<std::vector<uint32_t>> inliers(n);
  PackTwoViewOptions(options, packed_options.data());
  for (size_t k = 0; k < n; ++k) {
    const TwoViewEstimationTask& t = tasks[k];
    PackCamera(*t.camera1, &cameras[2 * kCameraValues * k]);
    PackCamera(*t.camera2, &cameras[2 * kCameraValues * k + kCameraValues]);
    inliers[k].resize(2 * std::max<size_t>(1, t.matches.size()));
    double* r = &records[8 * k];
    r[0] = addr(t.points1->data()); r[1] = static_cast<double>(t.points1->size());
    r[2] = addr(t.points2->data()); r[3] = static_cast<double>(t.points2->size());
    r[4] = addr(t.matches.data()); r[5] = static_cast<double>(t.matches.size());
    r[6] = addr(&results[kTwoViewResultValues * k]); r[7] = addr(inliers[k].data());
  }
  const double desc[6] = {calibrated ? 1.0 : 0.0, static_cast<double>(n), addr(packed_options.data()),
                          addr(cameras.data()), addr(records.data()), g_map_options[kPairWorkers]};
  if (cw_pairs_js(desc) != 1) return false;
  for (size_t k = 0; k < n; ++k) {
    tasks[k].geometry = UnpackTwoViewGeometry(&results[kTwoViewResultValues * k], inliers[k].data());
  }
  return true;
}

// Offers the positioning problem to Module.positioningSolver(descriptor) in the worker, suspending
// wasm (JavaScript Promise Integration) while it runs; resolves to 1 if it solved the problem. The
// descriptor holds doubles: centres, points, observations, fixed scale, Huber parameter, scale
// bound, iterations, function tolerance, then the addresses of centers, points, scales (f64),
// obs_center, obs_point (u32), obs_dir, obs_weight (f64).
EM_ASYNC_JS(int, cw_positioning_js, (const double* desc), {
  const solver = Module["positioningSolver"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});

bool PositionExternally(GlobalPositioningProblem& p) {
  const auto addr = [](const void* ptr) { return static_cast<double>(reinterpret_cast<uintptr_t>(ptr)); };
  const double desc[15] = {
      static_cast<double>(p.centers.size() / 3), static_cast<double>(p.points.size() / 3),
      static_cast<double>(p.scales.size()), static_cast<double>(p.fixed_scale), p.loss_scale,
      p.scale_lower_bound, static_cast<double>(p.max_num_iterations), p.function_tolerance,
      addr(p.centers.data()), addr(p.points.data()), addr(p.scales.data()), addr(p.obs_center.data()),
      addr(p.obs_point.data()), addr(p.obs_dir.data()), addr(p.obs_weight.data())};
  return cw_positioning_js(desc) == 1;
}
#endif

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* cw_error() { return g_error.c_str(); }

/** SIFT (COLMAP defaults, CPU) on an RGB image. Returns the number of features. */
EMSCRIPTEN_KEEPALIVE int cw_extract(const uint8_t* rgb, int width, int height) {
  return Guard([&] {
    InitLogging();
    if (!g_extractor) {
      FeatureExtractionOptions options(FeatureExtractorType::SIFT);
      options.use_gpu = false;
      options.num_threads = 1;
      g_extractor = FeatureExtractor::Create(options);
      THROW_CHECK_NOTNULL(g_extractor);
    }
    Bitmap bitmap(width, height, /*as_rgb=*/true);
    std::copy(rgb, rgb + static_cast<size_t>(width) * height * 3, bitmap.RowMajorData().begin());
    const Bitmap grey = bitmap.CloneAsGrey();
    FeatureKeypoints keypoints;
    THROW_CHECK(g_extractor->Extract(grey, &keypoints, &g_descriptors));
    g_keypoints.resize(keypoints.size() * 6);
    for (size_t i = 0; i < keypoints.size(); ++i) {
      const FeatureKeypoint& k = keypoints[i];
      const float v[6] = {k.x, k.y, k.a11, k.a12, k.a21, k.a22};
      std::copy(v, v + 6, g_keypoints.begin() + 6 * i);
    }
    return static_cast<int>(keypoints.size());
  });
}

EMSCRIPTEN_KEEPALIVE const float* cw_keypoints() { return g_keypoints.data(); }
EMSCRIPTEN_KEEPALIVE const uint8_t* cw_descriptors() { return g_descriptors.data.data(); }

/** New in-memory database with one SIMPLE_PINHOLE camera (focal 1.2 × max side,
 *  as `colmap feature_extractor`). */
EMSCRIPTEN_KEEPALIVE int cw_map_begin(int width, int height) {
  return Guard([&] {
    InitLogging();
    g_db = Database::Open(":memory:");
    g_width = width;
    g_height = height;
    g_camera = Camera();
    g_rig_id = kInvalidRigId;
    g_image_camera.clear();
    g_image_ids.clear();
    std::fill(std::begin(g_map_options), std::end(g_map_options), 0.0);
    return 0;
  });
}

/** Sets a global mapper option (MapOption) for the next cw_map_run; <= 0 keeps the default. */
EMSCRIPTEN_KEEPALIVE int cw_map_option(int key, double value) {
  return Guard([&] {
    THROW_CHECK_GE(key, 0);
    THROW_CHECK_LT(key, static_cast<int>(kNumMapOptions));
    g_map_options[key] = value;
    return 0;
  });
}

/** Adds the next image (input index = call order) with its keypoints (n × 6). */
EMSCRIPTEN_KEEPALIVE int cw_map_image(const char* name, const float* keypoints, int n) {
  return Guard([&] {
    // Cameras as feature_extractor makes them without EXIF: focal 1.2 × the larger side, the
    // principal point at the centre, no distortion; one per image, or one shared.
    const int model = static_cast<int>(g_map_options[kCameraModel]);
    const bool per_image = model == 1 || model == 3;
    if (per_image || g_rig_id == kInvalidRigId) {
      g_camera = Camera::CreateFromModelName(kInvalidCameraId, model == 1 || model == 2 ? "SIMPLE_RADIAL" : "SIMPLE_PINHOLE",
                                             1.2 * std::max(g_width, g_height), g_width, g_height);
      g_camera.camera_id = g_db->WriteCamera(g_camera);
      Rig rig;
      rig.AddRefSensor(g_camera.SensorId());
      g_rig_id = g_db->WriteRig(rig);
    }
    Image image;
    image.SetName(name);
    image.SetCameraId(g_camera.camera_id);
    image.SetImageId(g_db->WriteImage(image));
    g_image_camera[image.ImageId()] = g_camera;
    Frame frame;
    frame.SetRigId(g_rig_id);
    frame.AddDataId(image.DataId());
    g_db->WriteFrame(frame);
    FeatureKeypoints kps(n);
    for (int i = 0; i < n; ++i) {
      const float* k = keypoints + 6 * i;
      kps[i] = FeatureKeypoint(k[0], k[1], k[2], k[3], k[4], k[5]);
    }
    g_db->WriteKeypoints(image.ImageId(), kps);
    g_image_ids.push_back(image.ImageId());
    return static_cast<int>(g_image_ids.size()) - 1;
  });
}

/** Raw matches between input images a and b (n pairs of keypoint indices). */
EMSCRIPTEN_KEEPALIVE int cw_map_matches(int a, int b, const uint32_t* matches, int n) {
  return Guard([&] {
    FeatureMatches m(n);
    for (int i = 0; i < n; ++i) {
      m[i].point2D_idx1 = matches[2 * i];
      m[i].point2D_idx2 = matches[2 * i + 1];
    }
    g_db->WriteMatches(g_image_ids.at(a), g_image_ids.at(b), m);
    return 0;
  });
}

/** Geometric verification, view-graph calibration and the global mapper, all
 *  seeded with `seed`. Returns the number of registered images. */
EMSCRIPTEN_KEEPALIVE int cw_map_run(int seed) {
  return Guard([&] {
    SetPRNGSeed(seed);
    Timer timer;
    timer.Start();
    // `colmap geometric_verifier` on every matched pair
    TwoViewGeometryOptions geometry;
    geometry.ransac_options.random_seed = seed;
    std::unordered_map<image_t, std::vector<Eigen::Vector2d>> points;
    for (const image_t id : g_image_ids) {
      const FeatureKeypoints kps = g_db->ReadKeypoints(id);
      auto& p = points[id];
      p.resize(kps.size());
      for (size_t i = 0; i < kps.size(); ++i) p[i] = {kps[i].x, kps[i].y};
    }
    {
      // Each pair is independent (its RANSAC is seeded on its own), so pairs run in
      // parallel on threaded builds; results are written in pair order afterwards.
      const auto all = g_db->ReadAllMatches();
      std::vector<TwoViewGeometry> tvgs(all.size());
      bool external = false;
#ifdef COLMAP_WASM_JSPI
      {
        // Pairs below the inlier minimum are degenerate without estimation, as below.
        std::vector<TwoViewEstimationTask> tasks;
        std::vector<size_t> task_pair;
        for (size_t k = 0; k < all.size(); ++k) {
          const auto& [pair_id, matches] = all[k];
          if (matches.size() < static_cast<size_t>(geometry.min_num_inliers)) continue;
          const auto [id1, id2] = PairIdToImagePair(pair_id);
          TwoViewEstimationTask task;
          task.camera1 = &g_image_camera.at(id1);
          task.camera2 = &g_image_camera.at(id2);
          task.points1 = &points.at(id1);
          task.points2 = &points.at(id2);
          task.matches = matches;
          tasks.push_back(std::move(task));
          task_pair.push_back(k);
        }
        if (EstimatePairsExternally(/*calibrated=*/false, geometry, tasks)) {
          for (size_t k = 0; k < all.size(); ++k) {
            if (all[k].second.size() < static_cast<size_t>(geometry.min_num_inliers)) tvgs[k].config = TwoViewGeometry::DEGENERATE;
          }
          for (size_t t = 0; t < tasks.size(); ++t) tvgs[task_pair[t]] = std::move(tasks[t].geometry);
          external = true;
        }
      }
#endif
      const auto verify = [&](size_t k) {
        const auto& [pair_id, matches] = all[k];
        const auto [id1, id2] = PairIdToImagePair(pair_id);
        TwoViewGeometry tvg;
        if (matches.size() < static_cast<size_t>(geometry.min_num_inliers)) {
          tvg.config = TwoViewGeometry::DEGENERATE;
        } else {
          tvg = EstimateTwoViewGeometry(g_image_camera.at(id1), points.at(id1), g_image_camera.at(id2),
                                        points.at(id2), matches, geometry);
        }
        tvgs[k] = std::move(tvg);
      };
      if (!external) {
        ThreadPool pool(Threads());
        for (size_t k = 0; k < all.size(); ++k) pool.AddTask(verify, k);
        pool.Wait();
      }
      DatabaseTransaction transaction(g_db.get());
      for (size_t k = 0; k < all.size(); ++k) {
        const auto [id1, id2] = PairIdToImagePair(all[k].first);
        TwoViewGeometry& tvg = tvgs[k];
        if (tvg.config == TwoViewGeometry::UNDEFINED) continue;
        if (tvg.config == TwoViewGeometry::DEGENERATE ||
            tvg.inlier_matches.size() < static_cast<size_t>(geometry.min_num_inliers)) {
          tvg = TwoViewGeometry();
          tvg.config = TwoViewGeometry::DEGENERATE;
        }
        g_db->WriteTwoViewGeometry(id1, id2, tvg);
      }
    }
    std::fprintf(stderr, "[colmap] geometric verification in %.1f s\n", timer.ElapsedSeconds());
    if (g_map_options[kVerifyOnly] > 0) {
      // As `colmap exhaustive_matcher` leaves it: keypoints, matches and two-view geometries.
      g_db_bytes = SerializeSqliteDatabase(*g_db);
      g_poses.assign(g_image_ids.size() * 13, 0);
      g_intrinsics.assign(g_image_ids.size() * 4, 0);
      g_points.clear();
      g_tracks.clear();
      return 0;
    }
    // `colmap view_graph_calibrator`, seeded (natively it is not)
    timer.Restart();
    ViewGraphCalibrationOptions calibration;
    calibration.random_seed = seed;
    calibration.solver_options.num_threads = Threads();
#ifdef COLMAP_WASM_JSPI
    calibration.external_two_view_estimator = EstimatePairsExternally;
#endif
    if (!CalibrateViewGraph(calibration, g_db.get())) {
      std::fprintf(stderr, "[colmap] view graph calibration failed, continuing without it\n");
    }
    std::fprintf(stderr, "[colmap] view graph calibration in %.1f s\n", timer.ElapsedSeconds());
    // `colmap global_mapper`
    timer.Restart();
    GlobalPipelineOptions options;
    options.num_threads = Threads();
    options.random_seed = seed;
    options.mapper.keep_positioning_ordering = g_map_options[kPositioningOrdering] > 0;
    {
      auto& gp = options.mapper.global_positioning;
      switch (static_cast<int>(g_map_options[kPositioningSolver])) {
        case 2: gp.linear_solver_type = ceres::ITERATIVE_SCHUR; gp.preconditioner_type = ceres::SCHUR_JACOBI; break;
        case 3: gp.linear_solver_type = ceres::CGNR; gp.preconditioner_type = ceres::JACOBI; break;
        case 4: gp.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY; break;
        default: break;  // SPARSE_SCHUR
      }
    }
#ifdef COLMAP_WASM_JSPI
    if (g_map_options[kPositioningExternal] > 0) options.mapper.global_positioning.external_solver = PositionExternally;
#endif
    if (g_map_options[kBundleAdjustmentExternal] > 0) options.mapper.bundle_adjustment.external_solver = AdjustExternally;
    FLAGS_v = g_map_options[kVerbose] > 0 ? 2 : 0;
    const auto set = [](MapOption key, int* field) {
      if (g_map_options[key] > 0) *field = static_cast<int>(g_map_options[key]);
    };
    set(kKeepMaxNumTracks, &options.mapper.keep_max_num_tracks);
    set(kTrackRequiredTracksPerView, &options.mapper.track_required_tracks_per_view);
    set(kPositioningMaxNumIterations, &options.mapper.global_positioning.solver_options.max_num_iterations);
    set(kBundleAdjustmentNumIterations, &options.mapper.ba_num_iterations);
    auto manager = std::make_shared<ReconstructionManager>();
    GlobalPipeline(options, g_db, manager).Run();
    std::fprintf(stderr, "[colmap] global mapper in %.1f s\n", timer.ElapsedSeconds());

    g_poses.assign(g_image_ids.size() * 13, 0);
    g_intrinsics.assign(g_image_ids.size() * 4, 0);
    g_points.clear();
    g_tracks.clear();
    if (manager->Size() == 0) return 0;
    const auto rec = manager->Get(0);
    std::unordered_map<image_t, int> index;
    for (size_t i = 0; i < g_image_ids.size(); ++i) index[g_image_ids[i]] = static_cast<int>(i);
    const Camera& cam = rec->Cameras().begin()->second;
    g_camera_params[0] = cam.MeanFocalLength();
    g_camera_params[1] = cam.PrincipalPointX();
    g_camera_params[2] = cam.PrincipalPointY();
    int registered = 0;
    for (const image_t id : rec->RegImageIds()) {
      const Image& image = rec->Image(id);
      {
        const Camera& c = *image.CameraPtr();
        double* k = &g_intrinsics[4 * index.at(id)];
        k[0] = c.MeanFocalLength();
        k[1] = c.PrincipalPointX();
        k[2] = c.PrincipalPointY();
        k[3] = c.model_id == SimpleRadialCameraModel::model_id ? c.params[3] : 0.0;
      }
      const Rigid3d pose = image.CamFromWorld();
      const Eigen::Matrix3d R = pose.rotation().toRotationMatrix();
      double* out = &g_poses[13 * index.at(id)];
      out[0] = 1;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out[1 + 3 * r + c] = R(r, c);
      for (int k = 0; k < 3; ++k) out[10 + k] = pose.translation()(k);
      ++registered;
    }
    for (const auto& [point_id, point] : rec->Points3D()) {
      g_points.insert(g_points.end(), {point.xyz(0), point.xyz(1), point.xyz(2), point.error});
      g_tracks.push_back(static_cast<int32_t>(point.track.Length()));
      for (const auto& el : point.track.Elements()) {
        g_tracks.push_back(index.at(el.image_id));
        g_tracks.push_back(static_cast<int32_t>(el.point2D_idx));
      }
    }
    return registered;
  });
}

/** Two-view geometry of one pair, as the mapping worker would estimate it (EstimatePairsExternally):
 *  packed options and cameras, keypoints (x, y as f64), matches (index pairs); writes the packed
 *  result (kTwoViewResultValues) and the inlier matches. Any build; no database. */
EMSCRIPTEN_KEEPALIVE int cw_two_view(int calibrated, const double* options, const double* cameras,
                                     const double* points1, int n1, const double* points2, int n2,
                                     const uint32_t* matches, int num_matches, double* result, uint32_t* inliers) {
  return Guard([&] {
    InitLogging();
    const auto points = [](const double* xy, int n) {
      std::vector<Eigen::Vector2d> p(n);
      for (int i = 0; i < n; ++i) p[i] = {xy[2 * i], xy[2 * i + 1]};
      return p;
    };
    FeatureMatches m(num_matches);
    for (int i = 0; i < num_matches; ++i) {
      m[i].point2D_idx1 = matches[2 * i];
      m[i].point2D_idx2 = matches[2 * i + 1];
    }
    const TwoViewGeometry g = EstimateTwoView(calibrated != 0, UnpackCamera(cameras), points(points1, n1),
                                              UnpackCamera(cameras + kCameraValues), points(points2, n2), m,
                                              UnpackTwoViewOptions(options));
    PackTwoViewGeometry(g, result, inliers);
    return 0;
  });
}

EMSCRIPTEN_KEEPALIVE int cw_two_view_sizes(int which) {
  return which == 0 ? kTwoViewOptionValues : which == 1 ? kCameraValues : kTwoViewResultValues;
}

EMSCRIPTEN_KEEPALIVE const double* cw_res_camera() { return g_camera_params; }
/** The database's bytes after a kVerifyOnly run (an SQLite file), and their size. */
EMSCRIPTEN_KEEPALIVE const uint8_t* cw_map_db() { return g_db_bytes.data(); }
EMSCRIPTEN_KEEPALIVE double cw_map_db_size() { return static_cast<double>(g_db_bytes.size()); }
/** Per input index: focal length, principal point, radial distortion k (0 for SIMPLE_PINHOLE); zeros if unregistered. */
EMSCRIPTEN_KEEPALIVE const double* cw_res_intrinsics() { return g_intrinsics.data(); }
EMSCRIPTEN_KEEPALIVE const double* cw_res_poses() { return g_poses.data(); }
EMSCRIPTEN_KEEPALIVE int cw_res_num_points() { return static_cast<int>(g_points.size() / 4); }
EMSCRIPTEN_KEEPALIVE const double* cw_res_points() { return g_points.data(); }
EMSCRIPTEN_KEEPALIVE int cw_res_tracks_size() { return static_cast<int>(g_tracks.size()); }
EMSCRIPTEN_KEEPALIVE const int32_t* cw_res_tracks() { return g_tracks.data(); }

/** Frees the database and results. */
EMSCRIPTEN_KEEPALIVE void cw_map_end() {
  g_db.reset();
  g_image_camera.clear();
  std::vector<uint8_t>().swap(g_db_bytes);
  std::vector<double>().swap(g_poses);
  std::vector<double>().swap(g_intrinsics);
  std::vector<double>().swap(g_points);
  std::vector<int32_t>().swap(g_tracks);
}

}  // extern "C"
