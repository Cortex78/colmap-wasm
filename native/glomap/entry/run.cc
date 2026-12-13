// Native reference: glomap_run DATABASE OUTPUT_DIR, as `glomap mapper` on default options.
// GLOMAP_DUMP_BA=DIR writes every bundle adjustment problem GLOMAP builds to DIR/ba_<n>.bin, in the
// flat form of glomap-external-bundle-adjuster.patch, and lets Ceres solve it (for comparisons
// with the solvers of src/bundle-adjustment*.ts).
#include "mapper.h"

#include <colmap/util/file.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

namespace {

template <typename T>
void Put(std::ofstream& out, const std::vector<T>& v) {
  out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

bool DumpBundleAdjustment(const std::string& dir, glomap::BundleAdjustmentProblem& p) {
  static int n = 0;
  std::ofstream out(dir + "/ba_" + std::to_string(n++) + ".bin", std::ios::binary);
  const std::vector<double> head = {
      static_cast<double>(p.frame_mode.size()), static_cast<double>(p.camera_model.size()),
      static_cast<double>(p.point_constant.size()), static_cast<double>(p.obs_point.size()),
      static_cast<double>(p.camera_params.size()), static_cast<double>(p.loss_type), p.loss_scale,
      static_cast<double>(p.max_num_iterations), p.function_tolerance, p.gradient_tolerance, p.parameter_tolerance,
      static_cast<double>(p.max_num_consecutive_invalid_steps), p.initial_trust_region_radius,
      p.max_trust_region_radius, p.min_trust_region_radius, p.min_relative_decrease, p.min_lm_diagonal,
      p.max_lm_diagonal, p.jacobi_scaling ? 1.0 : 0.0};
  Put(out, head);
  Put(out, p.frames);
  Put(out, p.frame_mode);
  Put(out, p.frame_fixed_translation);
  Put(out, p.camera_model);
  Put(out, p.camera_offset);
  Put(out, p.camera_params);
  Put(out, p.camera_variable);
  Put(out, p.points);
  Put(out, p.point_constant);
  Put(out, p.obs_frame);
  Put(out, p.obs_camera);
  Put(out, p.obs_point);
  Put(out, p.obs_xy);
  std::printf("dumped bundle adjustment %d: %zu frames, %zu points, %zu observations\n", n - 1, p.frame_mode.size(),
              p.point_constant.size(), p.obs_point.size());
  return false;  // Ceres solves it
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: glomap_run DATABASE OUTPUT_DIR\n");
    return 1;
  }
  colmap::InitializeGlog(argv);
  FLAGS_alsologtostderr = true;
  colmap::CreateDirIfNotExists(argv[2], true);
  glomap::GlobalMapperOptions options;
  if (const char* dir = std::getenv("GLOMAP_DUMP_BA")) {
    const std::string d = dir;
    colmap::CreateDirIfNotExists(d, true);
    options.opt_ba.external_solver = [d](glomap::BundleAdjustmentProblem& p) { return DumpBundleAdjustment(d, p); };
  }
  const int registered = glomap_web::RunGlomapMapper(argv[1], argv[2], options);
  std::printf("registered %d\n", registered);
  return registered < 0 ? 1 : 0;
}
