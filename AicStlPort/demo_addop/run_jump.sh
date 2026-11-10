#!/bin/bash
# 跳板机(或任何装有完整 CANN 的兼容主机)上构建并运行 add_demo
# 用法:
#   CANN=<CANN安装根目录> ./run_jump.sh [device_id]
#   或先 source <CANN>/set_env.sh 后直接 ./run_jump.sh
set -e

CANN="${CANN:-${ASCEND_TOOLKIT_HOME:-}}"
if [ -z "$CANN" ]; then
    echo "[ERROR] 请指定 CANN 根目录: CANN=<路径> ./run_jump.sh, 或先 source <CANN>/set_env.sh" >&2
    exit 1
fi
DEV="${1:-0}"

ARCH_DIR="x86_64-linux"
[ -d "$CANN/aarch64-linux" ] && ARCH_DIR="aarch64-linux"

export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_HOME_PATH="$CANN"
export PATH="$CANN/bin:$PATH"
export LD_LIBRARY_PATH="$CANN/${ARCH_DIR}/lib64:$CANN/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"

echo "[INFO] CANN=$CANN ARCH=$ARCH_DIR"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$CANN/compiler/tikcpp/ascendc_kernel_cmake"
cmake --build build -j
./build/add_demo "$DEV"
