// Browser entry of GLOMAP 1.2.0 (glomap.mjs): `glomap mapper` on a COLMAP database handed over
// as bytes (the one colmap.mjs verified: map option 12, cw_map_db), the model read back as COLMAP's
// binary files. A C API; results stay valid until the next gl_run or gl_end.
#include "mapper.h"

#include <colmap/util/file.h>

#include <emscripten/emscripten.h>
#include <sqlite3.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string g_error;
std::vector<uint8_t> g_files[3];  // cameras.bin, images.bin, points3D.bin
double g_options[4];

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

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* gl_error() { return g_error.c_str(); }

/** Option for the next gl_run: 0 verbose (glog level 2). */
EMSCRIPTEN_KEEPALIVE int gl_option(int key, double value) {
  if (key < 0 || key >= 4) return -1;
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
    const int registered = glomap_web::RunGlomapMapper("/database.db", "/sparse", glomap::GlobalMapperOptions());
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

EMSCRIPTEN_KEEPALIVE void gl_end() {
  for (auto& f : g_files) std::vector<uint8_t>().swap(f);
}

}  // extern "C"
