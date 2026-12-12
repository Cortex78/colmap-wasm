#!/usr/bin/env bash
# GLOMAP 1.2.0 as PERF-GS runs it (`glomap mapper`), on its own COLMAP (c5f9cef, 3.13.0.dev0) and
# PoseLib 2.0.5, built for the browser into $COLMAP_WASM_DIR/build<tag>/glomap/glomap.{mjs,wasm}.
# Runs after ../fetch.sh and ../build.sh (Eigen, glog, Ceres and SQLite from the same prefix).
# Pinned sources: patches/colmap and patches/glomap are reapplied whenever they change.
set -e
R=${COLMAP_WASM_DIR:?set COLMAP_WASM_DIR}; H=$(cd "$(dirname "$0")" && pwd); S=$R/src; P=$R/prefix; B=$R/build
GLOMAP_COMMIT=0edb1b8435e0f9a594318908b81a31f078a51bf7     # tag 1.2.0
COLMAP_COMMIT=c5f9cefc87e5dd596b638e4cee0ff543c7d14755     # GLOMAP 1.2.0's FetchContent pin (3.13.0.dev0)
POSELIB_COMMIT=7e9f5f53372e43f89655040d4dfc4a00e5ace11c    # GLOMAP 1.2.0's FetchContent pin (2.0.5)

# Built with the variant's prefix (Eigen, glog, Ceres, SQLite from ../build.sh): WASM64=1, JSPI=1.
W64=OFF; MEM=""; TAG=""
if [ "${WASM64:-0}" = 1 ]; then W64=ON; MEM="-sMEMORY64=1"; TAG=64; fi
EH="-fexceptions"; JSP=OFF
if [ "${JSPI:-0}" = 1 ]; then EH="-fwasm-exceptions"; TAG="$TAG-jspi"; JSP=ON; fi
[ -n "$TAG" ] && { P=$R/prefix$TAG; B=$R/build$TAG; }
export EMSDK_PYTHON=${PYTHON:-python3} EMSDK_QUIET=1; source $R/emsdk/emsdk_env.sh
export PATH=$R/venv/bin:$PATH

checkout() {
  local repo=$1 dir=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then git init -q "$dir"; git -C "$dir" remote add origin "$repo"; fi
  if [ "$(git -C "$dir" rev-parse -q --verify HEAD 2>/dev/null)" != "$commit" ]; then
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q --force "$commit"
  fi
}
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
patched() {  # dir commit patchdir
  local dir=$1 commit=$2 pd=$3 id
  id=$(cat "$pd"/*.patch 2>/dev/null | sha256 /dev/stdin)
  if [ "$(cat "$dir/.patches-applied" 2>/dev/null)" != "$id" ]; then
    git -C "$dir" reset -q --hard "$commit"; git -C "$dir" clean -q -fd
    for p in "$pd"/*.patch; do [ -e "$p" ] && git -C "$dir" apply "$p"; done
    echo "$id" > "$dir/.patches-applied"
  fi
}
checkout https://github.com/colmap/glomap.git $S/glomap $GLOMAP_COMMIT
checkout https://github.com/colmap/colmap.git $S/colmap-glomap $COLMAP_COMMIT
checkout https://github.com/PoseLib/PoseLib.git $S/poselib-glomap $POSELIB_COMMIT
patched $S/glomap $GLOMAP_COMMIT $H/patches/glomap
patched $S/colmap-glomap $COLMAP_COMMIT $H/patches/colmap

sed -e 's/${COLMAP_VERSION}/3.13.0.dev0/; s/${GIT_COMMIT_ID}/c5f9cef/; s/${GIT_COMMIT_DATE}/2025-10-23/; s/${COLMAP_VERSION_MAJOR}/3/; s/${COLMAP_VERSION_MINOR}/13/; s/${COLMAP_VERSION_PATCH}/0/' \
  $S/colmap-glomap/src/colmap/util/version.cc.in > $B/version-glomap.cc
FLAGS="-O3 $EH $MEM"
echo "== glomap"
emcmake cmake -S $H/entry -B $B/glomap -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$P -DCMAKE_FIND_ROOT_PATH=$P \
  "-DCMAKE_CXX_FLAGS=$FLAGS" "-DCMAKE_C_FLAGS=$FLAGS" -DCOLMAP_WASM64=$W64 -DCOLMAP_JSPI=$JSP \
  -DCOLMAP_SRC=$S/colmap-glomap -DGLOMAP_SRC=$S/glomap -DPOSELIB_SRC=$S/poselib-glomap -DPREFIX=$P -DBOOST_INC=$R/inc \
  -DVERSION_CC=$B/version-glomap.cc -DSQLITE_LIB=$P/lib/libsqlite3.a \
  -DEigen3_DIR=$P/share/eigen3/cmake -Dglog_DIR=$P/lib/cmake/glog -DCeres_DIR=$P/lib/cmake/Ceres > $B/glomap.log 2>&1 || { tail -30 $B/glomap.log; exit 1; }
cmake --build $B/glomap >> $B/glomap.log 2>&1 || { grep -E "error" $B/glomap.log | head -30; exit 1; }
ls -la $B/glomap/glomap.wasm
