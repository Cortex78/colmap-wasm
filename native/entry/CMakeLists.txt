# colmap-wasm PoC: only the COLMAP parts needed by geometric verification and the
# global mapper, compiled with emscripten (single-threaded, no OpenMP/OIIO/faiss).
cmake_minimum_required(VERSION 3.20)
project(colmap_wasm CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(COLMAP_SRC "" CACHE PATH "COLMAP source root")
set(PREFIX "" CACHE PATH "wasm dependency prefix")
set(BOOST_INC "" CACHE PATH "directory containing boost/")
set(VERSION_CC "" CACHE FILEPATH "version.cc generated from COLMAP's version.cc.in")
# wasm64 (Memory64): the same code with 64-bit pointers and up to 16 GB of memory
# (Chrome 133+, Firefox 134+; not Safari). The dependencies must be built with
# -sMEMORY64=1 too (build.sh does it when WASM64=1).
option(COLMAP_WASM64 "Build for wasm64 (Memory64)" OFF)
if(COLMAP_WASM64)
  set(MEMORY_FLAGS -sMEMORY64=1 -sMAXIMUM_MEMORY=16GB)
else()
  set(MEMORY_FLAGS -sMAXIMUM_MEMORY=4GB)
endif()
# pthreads: a pool of workers created when the module loads (a worker cannot start a
# new one while the thread that asked for it blocks), enough for COLMAP's thread pool
# plus one Ceres context at up to 16 threads (web.cc's default). wasm64 uses mimalloc,
# which takes no global lock per allocation; in wasm32 its per-thread heaps exhaust the
# 4 GB address space, so wasm32 keeps dlmalloc.
option(COLMAP_THREADS "Build with pthreads" OFF)
if(COLMAP_THREADS)
  list(APPEND MEMORY_FLAGS -pthread "-sPTHREAD_POOL_SIZE=2*Math.min(16,navigator.hardwareConcurrency)+2"
       -sDEFAULT_PTHREAD_STACK_SIZE=2MB)
  if(COLMAP_WASM64)
    list(APPEND MEMORY_FLAGS -sMALLOC=mimalloc)
  endif()
endif()
# JSPI: native wasm exceptions (no JavaScript frame between cw_map_run and an async import) and
# JavaScript Promise Integration, so global positioning can wait on a WebGPU solver (Chrome 137+).
option(COLMAP_JSPI "Build with JSPI and wasm exceptions" OFF)
set(EH_FLAG -fexceptions)
if(COLMAP_JSPI)
  set(EH_FLAG -fwasm-exceptions)
  set(JSPI_FLAGS -sJSPI -sJSPI_EXPORTS=cw_map_run)
endif()
# Exports that take or return pointers: in wasm64 these convert BigInt <-> Number,
# in wasm32 pointer results above 2 GB come back unsigned.
set(POINTER_SIGS "SIGNATURE_CONVERSIONS=cw_error:p,cw_extract:_p__,cw_keypoints:p,cw_descriptors:p,cw_map_image:_pp_,cw_map_matches:___p_,cw_res_camera:p,cw_map_db:p,cw_res_intrinsics:p,cw_res_poses:p,cw_res_points:p,cw_res_tracks:p,cw_two_view:__ppp_p_p_pp")
set(WEB_EXPORTS _malloc,_free,_cw_error,_cw_extract,_cw_keypoints,_cw_descriptors,_cw_map_begin,_cw_map_option,_cw_map_image,_cw_map_matches,_cw_map_run,_cw_res_camera,_cw_map_db,_cw_map_db_size,_cw_res_intrinsics,_cw_res_poses,_cw_res_num_points,_cw_res_points,_cw_res_tracks_size,_cw_res_tracks,_cw_map_end,_cw_two_view,_cw_two_view_sizes)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(glog REQUIRED)
find_package(Ceres REQUIRED)
find_package(PoseLib REQUIRED)

set(C ${COLMAP_SRC}/src/colmap)
file(GLOB SRCS
  ${C}/util/*.cc ${C}/math/*.cc ${C}/geometry/*.cc ${C}/sensor/*.cc ${C}/scene/*.cc
  ${C}/optim/*.cc ${C}/estimators/*.cc ${C}/estimators/solvers/*.cc
  ${C}/estimators/cost_functions/*.cc ${C}/sfm/*.cc ${C}/feature/*.cc)
list(FILTER SRCS EXCLUDE REGEX "_test\\.cc$|/util/(cuda|cudacc|opengl_utils|oiio_utils|testing|gtest_main)\\.cc$|caspar|/sensor/bitmap\\.cc$|/scene/synthetic\\.cc$|/math/graph_cut\\.cc$|/estimators/coordinate_frame\\.cc$|_benchmark\\.cc$|/feature/(index|loma|onnx_matchers|onnx_utils)\\.cc$")
list(APPEND SRCS ${C}/controllers/global_pipeline.cc
     ${VERSION_CC} ${CMAKE_CURRENT_SOURCE_DIR}/stubs.cc)

# VLFeat (SIFT), scalar code paths only
set(V ${COLMAP_SRC}/src/thirdparty/VLFeat)
add_library(colmap_vlfeat STATIC ${V}/generic.c ${V}/host.c ${V}/imopv.c ${V}/mathop.c ${V}/random.c
  ${V}/scalespace.c ${V}/sift.c ${V}/covdet.c)
target_compile_definitions(colmap_vlfeat PUBLIC VL_DISABLE_AVX VL_DISABLE_SSE2 VL_DISABLE_OPENMP VL_DISABLE_THREADS)

add_library(colmap_wasm STATIC ${SRCS})
target_include_directories(colmap_wasm PUBLIC ${COLMAP_SRC}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${BOOST_INC} ${PREFIX}/include)
target_compile_definitions(colmap_wasm PUBLIC COLMAP_HASH_STD COLMAP_NO_CHOLMOD GLOG_VERSION_MAJOR=0 GLOG_VERSION_MINOR=7 GLOG_USE_GLOG_EXPORT)
if(COLMAP_JSPI)
  target_compile_definitions(colmap_wasm PUBLIC COLMAP_WASM_JSPI)
endif()
target_link_libraries(colmap_wasm PUBLIC colmap_vlfeat Ceres::ceres PoseLib::PoseLib glog::glog Eigen3::Eigen ${PREFIX}/lib/libsqlite3.a)

add_executable(colmap_gm main.cc)
target_link_libraries(colmap_gm colmap_wasm)
target_link_options(colmap_gm PRIVATE -sALLOW_MEMORY_GROWTH=1 ${MEMORY_FLAGS} -sNODERAWFS=1
  -sEXIT_RUNTIME=1 -sSTACK_SIZE=8MB ${EH_FLAG})

add_executable(colmap_sift sift_main.cc)
# Node tools are CommonJS: .cjs, so a "type": "module" package.json doesn't turn them into ES modules.
set_target_properties(colmap_gm colmap_sift PROPERTIES SUFFIX ".cjs")
target_link_libraries(colmap_sift colmap_wasm)
target_link_options(colmap_sift PRIVATE -sALLOW_MEMORY_GROWTH=1 ${MEMORY_FLAGS} -sNODERAWFS=1
  -sEXIT_RUNTIME=1 -sSTACK_SIZE=8MB ${EH_FLAG})

# Browser build: ES module for a Web Worker (src/worker.ts).
add_executable(colmap_web web.cc)
target_link_libraries(colmap_web colmap_wasm)
set_target_properties(colmap_web PROPERTIES OUTPUT_NAME colmap SUFFIX ".mjs")
target_link_options(colmap_web PRIVATE -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker
  -sALLOW_MEMORY_GROWTH=1 ${MEMORY_FLAGS} -sSTACK_SIZE=8MB ${EH_FLAG} ${JSPI_FLAGS} -sFILESYSTEM=0
  -sEXPORTED_FUNCTIONS=${WEB_EXPORTS} -s${POINTER_SIGS}
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAP32,HEAPU32,UTF8ToString,stringToNewUTF8)

# The same module for Node (ENVIRONMENT=node), for test/wasm-smoke.mjs only.
add_executable(colmap_web_node web.cc)
target_link_libraries(colmap_web_node colmap_wasm)
set_target_properties(colmap_web_node PROPERTIES OUTPUT_NAME colmap-node SUFFIX ".mjs")
target_link_options(colmap_web_node PRIVATE -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=node
  -sALLOW_MEMORY_GROWTH=1 ${MEMORY_FLAGS} -sSTACK_SIZE=8MB ${EH_FLAG} ${JSPI_FLAGS} -sFILESYSTEM=0
  -sEXPORTED_FUNCTIONS=${WEB_EXPORTS} -s${POINTER_SIGS}
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAP32,HEAPU32,UTF8ToString,stringToNewUTF8)
