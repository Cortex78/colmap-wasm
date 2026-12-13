// Browser entry of GLOMAP 1.2.0 (glomap.mjs): `glomap mapper` on a COLMAP database handed over
// as bytes (the one colmap.mjs verified: map option 12, cw_map_db), the model read back as COLMAP's
// binary files. A C API; results stay valid until the next gl_run or gl_end.
#include "mapper.h"

#include "glomap/estimators/bundle_adjustment.h"
#include <colmap/estimators/bundle_adjustment.h>
#include "glomap/estimators/global_positioning.h"
#include "glomap/estimators/relpose_estimation.h"

#include <colmap/util/file.h>

#include <emscripten/emscripten.h>
#include <sqlite3.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

// gl_option keys.
enum GlOption {
  kVerbose = 0,       // glog level 2
  kRelposeWorkers = 1,  // > 0: relative poses in this many workers (JSPI builds, Module.relposeSolver)
  kPositioningExternal = 2,  // > 0: global positioning offered to Module.positioningSolver (JSPI builds)
  kBundleAdjustmentExternal = 3,  // > 0: bundle adjustment offered to Module.baSolver (JSPI builds)
  kNumGlOptions = 4,
};

std::string g_error;
std::vector<uint8_t> g_files[3];  // cameras.bin, images.bin, points3D.bin
double g_options[kNumGlOptions];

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
  google::InitGoogleLogging("glomap");
  FLAGS_logtostderr = true;
  done = true;
}

// As PERF-GS hands it to glomap (pipeline.py, _GLOMAP_DROP): without the descriptors and
// pose_priors tables, whose COLMAP 4 schemas this COLMAP (3.13.0.dev0) cannot read.
void DropTables(const char* path) {
  sqlite3* db = nullptr;
  if (sqlite3_open(path, &db) != SQLITE_OK) throw std::runtime_error("cannot open the database");
  char* message = nullptr;
  const int rc = sqlite3_exec(db, "DROP TABLE IF EXISTS descriptors; DROP TABLE IF EXISTS pose_priors;", nullptr, nullptr, &message);
  const std::string error = message ? message : "";
  sqlite3_free(message);
  sqlite3_close(db);
  if (rc != SQLITE_OK) throw std::runtime_error("cannot drop tables: " + error);
}

std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Relative poses outside (glomap::RelativePoseEstimationOptions::external_estimator). The descriptor
// (doubles): pairs, images, then the addresses of the image table (kImageValues per image: the
// features' address and count, then the camera as kCameraValues), the pair table (image indices,
// the matches' address (int32, n × 2 column-major) and count) and the results (kResultValues per
// pair: 1 if estimated, the rotation x, y, z, w, the translation), and the workers.
constexpr int kCameraValues = 16;  // model id, width, height, number of params, params (at most 12)
constexpr int kImageValues = 2 + kCameraValues;
constexpr int kPairValues = 4;
constexpr int kResultValues = 8;

void PackCamera(const glomap::Camera& camera, double* out) {
  if (camera.params.size() > kCameraValues - 4) throw std::runtime_error("camera with too many parameters");
  out[0] = static_cast<double>(camera.model_id);
  out[1] = static_cast<double>(camera.width);
  out[2] = static_cast<double>(camera.height);
  out[3] = static_cast<double>(camera.params.size());
  for (size_t i = 0; i < camera.params.size(); ++i) out[4 + i] = camera.params[i];
}

glomap::Camera UnpackCamera(const double* in) {
  colmap::Camera camera;
  camera.model_id = static_cast<colmap::CameraModelId>(static_cast<int>(in[0]));
  camera.width = static_cast<size_t>(in[1]);
  camera.height = static_cast<size_t>(in[2]);
  camera.params.assign(in + 4, in + 4 + static_cast<int>(in[3]));
  return glomap::Camera(camera);
}

#ifdef COLMAP_WASM_JSPI
// Global positioning and bundle adjustment outside Ceres, through the descriptors of colmap.mjs
// (native/entry/web.cc: PositionExternally, AdjustExternally), so that the same solvers
// (src/positioning-worker.ts, src/bundle-worker.ts) take them.
EM_ASYNC_JS(int, gl_positioning_js, (const double* desc), {
  const solver = Module["positioningSolver"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});

bool PositionExternally(glomap::GlobalPositioningProblem& p) {
  const auto addr = [](const void* ptr) { return static_cast<double>(reinterpret_cast<uintptr_t>(ptr)); };
  const double desc[15] = {
      static_cast<double>(p.centers.size() / 3), static_cast<double>(p.points.size() / 3),
      static_cast<double>(p.scales.size()), static_cast<double>(p.fixed_scale), p.loss_scale,
      p.scale_lower_bound, static_cast<double>(p.max_num_iterations), p.function_tolerance,
      addr(p.centers.data()), addr(p.points.data()), addr(p.scales.data()), addr(p.obs_center.data()),
      addr(p.obs_point.data()), addr(p.obs_dir.data()), addr(p.obs_weight.data())};
  return gl_positioning_js(desc) == 1;
}

constexpr int kBundleAdjustmentDescriptor = 36;

EM_ASYNC_JS(int, gl_ba_js, (double* desc), {
  const solver = Module["baSolver"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});

// GLOMAP's problems and COLMAP's points-only ones share the fields read here. `partial`: -2 if a
// partial solution (termination 3) is taken, else -1.
template <typename Problem>
bool AdjustThroughSolver(Problem& p, double partial) {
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
      partial, 0, 0, 0};
  if (gl_ba_js(desc) != 1) return false;
  p.termination = static_cast<int>(desc[32]);
  p.initial_cost = desc[33];
  p.final_cost = desc[34];
  p.iterations = static_cast<int>(desc[35]);
  return true;
}

bool AdjustExternally(glomap::BundleAdjustmentProblem& p) { return AdjustThroughSolver(p, -2); }

// COLMAP's points-only adjustments of GLOMAP's retriangulation (patch colmap-external-points-
// bundle-adjuster): no partial solutions, a declined or failed one goes to Ceres.
bool AdjustPointsExternally(colmap::ExternalBundleAdjustmentProblem& p) {
  return AdjustThroughSolver(p, -1) && p.termination != 2;
}

EM_ASYNC_JS(int, gl_relpose_js, (const double* desc), {
  const solver = Module["relposeSolver"];
  if (!solver) return 0;
  return (await solver(Number(desc))) ? 1 : 0;
});

bool EstimateRelativePosesExternally(glomap::ViewGraph& view_graph,
                                     std::unordered_map<glomap::camera_t, glomap::Camera>& cameras,
                                     std::unordered_map<glomap::image_t, glomap::Image>& images,
                                     const std::vector<glomap::image_pair_t>& pair_ids) {
  const auto addr = [](const void* ptr) { return static_cast<double>(reinterpret_cast<uintptr_t>(ptr)); };
  std::unordered_map<glomap::image_t, int> index;
  std::vector<double> image_table;
  const auto image_index = [&](glomap::image_t id) {
    const auto it = index.find(id);
    if (it != index.end()) return it->second;
    const glomap::Image& image = images.at(id);
    const int k = static_cast<int>(index.size());
    index.emplace(id, k);
    image_table.resize(image_table.size() + kImageValues);
    double* v = image_table.data() + image_table.size() - kImageValues;
    v[0] = addr(image.features.data());
    v[1] = static_cast<double>(image.features.size());
    PackCamera(cameras.at(image.camera_id), v + 2);
    return k;
  };
  std::vector<double> pair_table(kPairValues * pair_ids.size());
  for (size_t k = 0; k < pair_ids.size(); ++k) {
    const glomap::ImagePair& pair = view_graph.image_pairs.at(pair_ids[k]);
    double* v = pair_table.data() + kPairValues * k;
    v[0] = image_index(pair.image_id1);
    v[1] = image_index(pair.image_id2);
    v[2] = addr(pair.matches.data());
    v[3] = static_cast<double>(pair.matches.rows());
  }
  std::vector<double> results(kResultValues * pair_ids.size(), 0.0);
  double desc[6] = {static_cast<double>(pair_ids.size()), static_cast<double>(index.size()), addr(image_table.data()),
                    addr(pair_table.data()), addr(results.data()), g_options[kRelposeWorkers]};
  if (gl_relpose_js(desc) != 1) return false;
  for (size_t k = 0; k < pair_ids.size(); ++k) {
    glomap::ImagePair& pair = view_graph.image_pairs.at(pair_ids[k]);
    const double* r = results.data() + kResultValues * k;
    if (r[0] != 1) {
      pair.is_valid = false;
      continue;
    }
    pair.cam2_from_cam1.rotation.coeffs() << r[1], r[2], r[3], r[4];
    pair.cam2_from_cam1.translation << r[5], r[6], r[7];
  }
  return true;
}
#endif

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* gl_error() { return g_error.c_str(); }

/**
 * Option for the next gl_run (GlOption): 0 verbose (glog level 2), 1 relative-pose workers,
 * 2 external global positioning, 3 external bundle adjustment.
 */
EMSCRIPTEN_KEEPALIVE int gl_option(int key, double value) {
  if (key < 0 || key >= kNumGlOptions) return -1;
  g_options[key] = value;
  return 0;
}

/** Runs the mapper on the database bytes; returns the number of registered images (-1 on error). */
EMSCRIPTEN_KEEPALIVE int gl_run(const uint8_t* db, int size) {
  return Guard([&] {
    InitLogging();
    FLAGS_v = g_options[0] > 0 ? 2 : 0;
    {
      std::ofstream out("/database.db", std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(db), size);
    }
    DropTables("/database.db");
    colmap::CreateDirIfNotExists("/sparse", true);
    glomap::GlobalMapperOptions options;
#ifdef COLMAP_WASM_JSPI
    if (g_options[kRelposeWorkers] > 0) options.opt_relpose.external_estimator = EstimateRelativePosesExternally;
    if (g_options[kPositioningExternal] > 0) options.opt_gp.external_solver = PositionExternally;
    if (g_options[kBundleAdjustmentExternal] > 0) options.opt_ba.external_solver = AdjustExternally;
    colmap::ExternalPointsBundleAdjustmentSolver() =
        g_options[kBundleAdjustmentExternal] > 0 ? std::function<bool(colmap::ExternalBundleAdjustmentProblem&)>(AdjustPointsExternally)
                                                 : nullptr;
#endif
    const int registered = glomap_web::RunGlomapMapper("/database.db", "/sparse", options);
    if (registered < 0) throw std::runtime_error("the database has no image pairs");
    const char* names[3] = {"cameras.bin", "images.bin", "points3D.bin"};
    for (int i = 0; i < 3; ++i) g_files[i] = ReadFile(std::string("/sparse/0/") + names[i]);
    std::remove("/database.db");
    return registered;
  });
}

/** The model's files: 0 cameras.bin, 1 images.bin, 2 points3D.bin. */
EMSCRIPTEN_KEEPALIVE const uint8_t* gl_res_file(int which) { return g_files[which].data(); }
EMSCRIPTEN_KEEPALIVE int gl_res_file_size(int which) { return static_cast<int>(g_files[which].size()); }

/**
 * One pair's relative pose, as GLOMAP's EstimateRelativePoses computes it (for the workers of
 * Module.relposeSolver): two packed cameras (2 × kCameraValues), the matched points (n × 2 each),
 * kResultValues out. 0 if estimated, 1 if the estimation threw.
 */
EMSCRIPTEN_KEEPALIVE int gl_relpose(const double* cameras, const double* points1, const double* points2, int n,
                                    double* out) {
  std::vector<Eigen::Vector2d> p1(n), p2(n);
  for (int i = 0; i < n; ++i) {
    p1[i] = Eigen::Vector2d(points1[2 * i], points1[2 * i + 1]);
    p2[i] = Eigen::Vector2d(points2[2 * i], points2[2 * i + 1]);
  }
  colmap::Rigid3d rel;
  const bool ok = glomap::EstimateRelativePose(UnpackCamera(cameras), UnpackCamera(cameras + kCameraValues), p1, p2,
                                               glomap::RelativePoseEstimationOptions(), &rel);
  out[0] = ok ? 1 : 0;
  if (ok) {
    for (int i = 0; i < 4; ++i) out[1 + i] = rel.rotation.coeffs()[i];
    for (int i = 0; i < 3; ++i) out[5 + i] = rel.translation[i];
  }
  return ok ? 0 : 1;
}

/** Sizes in doubles: 0 a packed camera, 1 an image table entry, 2 a pair table entry, 3 a result. */
EMSCRIPTEN_KEEPALIVE int gl_relpose_sizes(int which) {
  const int sizes[4] = {kCameraValues, kImageValues, kPairValues, kResultValues};
  return which >= 0 && which < 4 ? sizes[which] : -1;
}

EMSCRIPTEN_KEEPALIVE void gl_end() {
  for (auto& f : g_files) std::vector<uint8_t>().swap(f);
}

}  // extern "C"
