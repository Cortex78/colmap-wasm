# GLOMAP 1.2.0 on its COLMAP (c5f9cef, 3.13.0.dev0) and PoseLib 2.0.5, as PERF-GS runs it
# (`glomap mapper`), built with Emscripten for the browser (glomap.mjs) or natively for a
# reference run (glomap_run). Only the mapper: no image I/O, no OpenMP, Eigen's sparse Cholesky
# for Ceres and for GLOMAP's L1 solver (patches/), single-threaded unless COLMAP_THREADS.
cmake_minimum_required(VERSION 3.20)
project(glomap_wasm CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(COLMAP_SRC "" CACHE PATH "COLMAP (c5f9cef) source root")
set(GLOMAP_SRC "" CACHE PATH "GLOMAP 1.2.0 source root")
set(POSELIB_SRC "" CACHE PATH "PoseLib 2.0.5 source root")
set(PREFIX "" CACHE PATH "dependency prefix (Emscripten builds)")
set(BOOST_INC "" CACHE PATH "directory containing boost/")
set(VERSION_CC "" CACHE FILEPATH "version.cc generated from COLMAP's version.cc.in")
set(SQLITE_LIB "" CACHE FILEPATH "SQLite static library (Emscripten builds)")
option(COLMAP_WASM64 "Build for wasm64 (Memory64)" OFF)
option(COLMAP_JSPI "Build with JSPI and wasm exceptions" OFF)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(glog REQUIRED)
find_package(Ceres REQUIRED)

# PoseLib 2.0.5 from source (the COLMAP 4.2.1 build has another PoseLib in the prefix).
file(GLOB_RECURSE POSELIB_SRCS ${POSELIB_SRC}/PoseLib/*.cc)
list(FILTER POSELIB_SRCS EXCLUDE REGEX "/(pybind|benchmark|tests)/")
set(POSELIB_GEN ${CMAKE_CURRENT_BINARY_DIR}/poselib_gen)
file(READ ${POSELIB_SRC}/PoseLib/CMakeLists.txt POSELIB_CMAKE)
string(REGEX MATCH "set\\(HEADERS_PUBLIC([^)]*)\\)" _ ${POSELIB_CMAKE})
string(REGEX MATCHALL "[A-Za-z0-9_/]+\\.h" POSELIB_HEADERS "${CMAKE_MATCH_1}")
set(POSELIB_UMBRELLA "#ifndef POSELIB_H\n#define POSELIB_H\n")
foreach(h ${POSELIB_HEADERS})
  string(APPEND POSELIB_UMBRELLA "#include \"PoseLib/${h}\"\n")
endforeach()
string(APPEND POSELIB_UMBRELLA "#endif\n")
file(WRITE ${POSELIB_GEN}/PoseLib/poselib.h "${POSELIB_UMBRELLA}")
add_library(poselib205 STATIC ${POSELIB_SRCS})
target_include_directories(poselib205 PUBLIC ${POSELIB_SRC} ${POSELIB_GEN})
target_link_libraries(poselib205 PUBLIC Eigen3::Eigen)

set(C ${COLMAP_SRC}/src/colmap)
file(GLOB COLMAP_SRCS
  ${C}/util/*.cc ${C}/math/*.cc ${C}/geometry/*.cc ${C}/sensor/*.cc ${C}/scene/*.cc
  ${C}/optim/*.cc ${C}/estimators/*.cc ${C}/sfm/*.cc ${C}/feature/types.cc ${C}/feature/utils.cc
  ${C}/controllers/incremental_pipeline.cc)
list(FILTER COLMAP_SRCS EXCLUDE REGEX "_test\\.cc$|_benchmark\\.cc$|/util/(cuda|cudacc|opengl_utils|testing|gtest_main)\\.cc$|/sensor/bitmap\\.cc$|/scene/synthetic\\.cc$|/math/graph_cut\\.cc$|/estimators/coordinate_frame\\.cc$")
list(APPEND COLMAP_SRCS ${VERSION_CC} ${CMAKE_CURRENT_SOURCE_DIR}/stubs.cc)

file(GLOB_RECURSE GLOMAP_SRCS ${GLOMAP_SRC}/glomap/*.cc)
list(FILTER GLOMAP_SRCS EXCLUDE REGEX "_test\\.cc$|/exe/|/glomap\\.cc$|option_manager\\.cc$")

add_library(glomap_core STATIC ${COLMAP_SRCS} ${GLOMAP_SRCS})
target_include_directories(glomap_core PUBLIC ${GLOMAP_SRC} ${COLMAP_SRC}/src ${CMAKE_CURRENT_SOURCE_DIR}/../../entry/include ${BOOST_INC})
if(PREFIX)
  target_include_directories(glomap_core PUBLIC ${PREFIX}/include)
endif()
if(NOT DEFINED glog_VERSION_MAJOR)
  set(glog_VERSION_MAJOR 0)
  set(glog_VERSION_MINOR 7)
endif()
target_compile_definitions(glomap_core PUBLIC COLMAP_HASH_STD COLMAP_NO_CHOLMOD GLOG_VERSION_MAJOR=${glog_VERSION_MAJOR} GLOG_VERSION_MINOR=${glog_VERSION_MINOR} GLOG_USE_GLOG_EXPORT)
if(SQLITE_LIB)
  set(SQLITE ${SQLITE_LIB})
else()
  find_library(SQLITE sqlite3 REQUIRED)
endif()
target_link_libraries(glomap_core PUBLIC poselib205 Ceres::ceres glog::glog Eigen3::Eigen ${SQLITE})

if(NOT EMSCRIPTEN)
  # Native reference: glomap_run <database> <output dir> [seed], as `glomap mapper`.
  add_executable(glomap_run run.cc)
  target_link_libraries(glomap_run glomap_core)
  return()
endif()

if(COLMAP_WASM64)
  set(MEMORY_FLAGS -sMEMORY64=1 -sMAXIMUM_MEMORY=16GB)
else()
  set(MEMORY_FLAGS -sMAXIMUM_MEMORY=4GB)
endif()
set(EH_FLAG -fexceptions)
if(COLMAP_JSPI)
  set(EH_FLAG -fwasm-exceptions)
  set(JSPI_FLAGS -sJSPI -sJSPI_EXPORTS=gl_run)
  target_compile_definitions(glomap_core PUBLIC COLMAP_WASM_JSPI)
endif()
set(GL_EXPORTS _malloc,_free,_gl_error,_gl_run,_gl_res_file,_gl_res_file_size,_gl_option,_gl_end,_gl_relpose,_gl_relpose_sizes)
set(GL_SIGS "SIGNATURE_CONVERSIONS=gl_error:p,gl_run:_p_,gl_res_file:p_,gl_relpose:_ppp_p")

foreach(target glomap glomap-node)
  add_executable(${target} web.cc)
  target_link_libraries(${target} glomap_core)
  set_target_properties(${target} PROPERTIES OUTPUT_NAME ${target} SUFFIX ".mjs")
  if(target STREQUAL "glomap")
    set(ENV_FLAG -sENVIRONMENT=worker)
  else()
    set(ENV_FLAG -sENVIRONMENT=node)
  endif()
  target_link_options(${target} PRIVATE -sMODULARIZE=1 -sEXPORT_ES6=1 ${ENV_FLAG}
    -sALLOW_MEMORY_GROWTH=1 ${MEMORY_FLAGS} -sSTACK_SIZE=8MB ${EH_FLAG} ${JSPI_FLAGS}
    -sEXPORTED_FUNCTIONS=${GL_EXPORTS} -s${GL_SIGS}
    -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAP32,HEAPU32,UTF8ToString,stringToNewUTF8)
endforeach()
