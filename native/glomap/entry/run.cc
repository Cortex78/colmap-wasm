// Native reference: glomap_run DATABASE OUTPUT_DIR, as `glomap mapper` on default options.
#include "mapper.h"

#include <colmap/util/file.h>

#include <cstdio>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: glomap_run DATABASE OUTPUT_DIR\n");
    return 1;
  }
  colmap::InitializeGlog(argv);
  FLAGS_alsologtostderr = true;
  colmap::CreateDirIfNotExists(argv[2], true);
  const int registered = glomap_web::RunGlomapMapper(argv[1], argv[2], glomap::GlobalMapperOptions());
  std::printf("registered %d\n", registered);
  return registered < 0 ? 1 : 0;
}
