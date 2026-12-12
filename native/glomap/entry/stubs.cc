// The parts of COLMAP's Bitmap (FreeImage, excluded here) that the mapper links: only point-colour
// extraction uses them, which runs with `--image_path`; the browser entry maps without it and
// colours points from the decoded photos instead (src/colmap-files.ts pointColor).
#include "colmap/sensor/bitmap.h"

#include <stdexcept>

namespace colmap {

Bitmap::FreeImageHandle::FreeImageHandle() : ptr(nullptr) {}
Bitmap::FreeImageHandle::~FreeImageHandle() = default;
Bitmap::Bitmap() : width_(0), height_(0), channels_(0) {}

bool Bitmap::Read(const std::string& path, const bool as_rgb) {
  (void)as_rgb;
  throw std::runtime_error("no image reading in this build: " + path);
}

bool Bitmap::InterpolateBilinear(double, double, BitmapColor<float>*) const { return false; }

}  // namespace colmap
