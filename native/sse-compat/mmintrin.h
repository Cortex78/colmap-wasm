/* SIMD=2 builds only. Eigen 3.4.0 includes <mmintrin.h> before its SSE headers whenever __SSE__ is
 * defined; emscripten's compat headers cover SSE to SSE4.2 (and AVX) but not MMX, so clang's x86-only
 * header was found instead and stopped the build. Eigen's SSE paths use no __m64 type, so this header
 * declares nothing. */
#pragma once
