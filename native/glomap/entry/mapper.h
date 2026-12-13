// `glomap mapper --database_path DB --output_path OUT` (GLOMAP 1.2.0, glomap/exe/global_mapper.cc)
// on default options, shared by the browser entry (web.cc) and the native reference (run.cc).
// Without --image_path: point colours are filled in by the caller from the decoded photos.
#pragma once

#include "glomap/controllers/global_mapper.h"
#include "glomap/estimators/bundle_adjustment.h"
#include "glomap/io/colmap_io.h"
#include "glomap/types.h"

#include <colmap/scene/database.h>
#include <colmap/util/logging.h>
#include <colmap/util/timer.h>

#include <string>
#include <unordered_map>

namespace glomap_web {

// Returns the number of registered images, or -1 if the database has no image pairs.
inline int RunGlomapMapper(const std::string& database_path, const std::string& output_path,
                           glomap::GlobalMapperOptions mapper_options) {
  using namespace glomap;
  mapper_options.opt_gp.constraint_type = GlobalPositionerOptions::ONLY_POINTS;

  ViewGraph view_graph;
  std::unordered_map<rig_t, Rig> rigs;
  std::unordered_map<camera_t, Camera> cameras;
  std::unordered_map<frame_t, Frame> frames;
  std::unordered_map<image_t, Image> images;
  std::unordered_map<track_t, Track> tracks;

  auto database = colmap::Database::Open(database_path);
  ConvertDatabaseToGlomap(*database, view_graph, rigs, cameras, frames, images);
  if (view_graph.image_pairs.empty()) {
    LOG(ERROR) << "Can't continue without image pairs";
    return -1;
  }

  GlobalMapper global_mapper(mapper_options);
  LOG(INFO) << "Loaded database";
  colmap::Timer run_timer;
  run_timer.Start();
  global_mapper.Solve(*database, view_graph, rigs, cameras, frames, images, tracks);
  run_timer.Pause();
  LOG(INFO) << "Reconstruction done in " << run_timer.ElapsedSeconds() << " seconds";

  WriteGlomapReconstruction(output_path, rigs, cameras, frames, images, tracks, "bin", "");
  LOG(INFO) << "Export to COLMAP reconstruction done";

  int registered = 0;
  for (const auto& [image_id, image] : images) registered += image.IsRegistered() ? 1 : 0;
  return registered;
}

}  // namespace glomap_web
