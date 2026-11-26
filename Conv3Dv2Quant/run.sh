#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Quant 一键编译运行脚本(int8 反量化 conv3dv2, NDHWC 输出)
# CANN 路径不硬编码, 从环境变量 ASCEND_TOOLKIT_HOME 获取, 用法:
#   source /path/to/cann/set_env.sh && bash run.sh [-d <device_id>] [-c <case_id>]
#   bash run.sh /path/to/cann [-d <device_id>] [-c <case_id>]   (第一个参数为目录时视为 CANN 安装路径)
#   bash run.sh [-d <device_id>] [-c <case_id>]                 (已 source CANN 环境时, 选项直接透传给可执行文件)
# device id 选项: -d <id> 或 --device <id>, 不传默认 0; case 选项: -c <id>, 不传默认 0
# 预编译模式: PREBUILT=1 bash run.sh ...
#   适用"编译环境无编译器"的目标机: 跳过迁移自检与 cmake 编译, 直接使用随包携带的
#   build/conv3dquant_test(由编译环境打包); libopapi 加载路径自检仍然生效

set -e

if [ $# -ge 1 ] && [ -d "$1" ] && [[ "$1" != -* ]]; then
    CANN_ROOT=$(cd "$1" && pwd)
    if [ ! -f "${CANN_ROOT}/set_env.sh" ]; then
        echo "[run.sh][ERROR] ${CANN_ROOT}/set_env.sh not found"
        exit 1
    fi
    source "${CANN_ROOT}/set_env.sh"
    shift # 消耗 CANN 路径参数, 剩余参数(如 -d <device_id>)透传给可执行文件
fi

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "[run.sh][ERROR] ASCEND_TOOLKIT_HOME is empty, CANN environment not loaded."
    echo "  Usage 1: source /path/to/cann/set_env.sh && bash run.sh"
    echo "  Usage 2: bash run.sh /path/to/cann"
    exit 1
fi

CANN_HOME=${ASCEND_TOOLKIT_HOME}
echo "[run.sh] CANN_HOME = \${ASCEND_TOOLKIT_HOME} = ${CANN_HOME}"

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
APP=${BUILD_DIR}/conv3dquant_test

# 迁移自检 + 编译: PREBUILT=1 时跳过(目标机无编译器, 使用随包二进制), 仅要求二进制存在
if [ "${PREBUILT:-0}" -eq 1 ]; then
    echo "[run.sh] PREBUILT=1, skip build (prebuilt binary from compile environment)"
    if [ ! -x "${APP}" ]; then
        echo "[run.sh][ERROR] ${APP} not found or not executable, prebuilt package incomplete."
        exit 1
    fi
else
    # 迁移自检: 环境变量变化不会触发 cmake 自动重新配置,
    # 若 build 缓存的 CANN_HOME 与当前环境不一致(如整目录拷贝到新机器/更换 CANN 版本), 自动清理重编
    if [ -f "${BUILD_DIR}/CMakeCache.txt" ]; then
        CACHED_CANN=$(grep -E "^CANN_HOME:INTERNAL=|^CANN_HOME:" "${BUILD_DIR}/CMakeCache.txt" | head -1 | cut -d= -f2)
        if [ "${CACHED_CANN}" != "${CANN_HOME}" ]; then
            echo "[run.sh] CANN_HOME changed (cached: ${CACHED_CANN} -> now: ${CANN_HOME}), clean rebuild"
            rm -rf "${BUILD_DIR}"
        fi
    fi

    # 1. 编译(兼容旧版 cmake: 不用 -S/-B, 走 mkdir + 相对路径方式)
    mkdir -p "${BUILD_DIR}"
    (cd "${BUILD_DIR}" && cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release -DCANN_HOME="${CANN_HOME}")
    cmake --build "${BUILD_DIR}" -j
fi

# 2. 环境自检: 实际加载的 opapi 库必须来自编译时使用的 CANN(realpath 规范化后比对, 兼容符号链接路径)
#    分立库布局检查 libopapi_nn.so(算子实现所在库), 不存在则回退检查 libopapi.so
ACTUAL_LIB=$(ldd "${APP}" | grep -E "libopapi_nn\.so|libopapi\.so" | head -1 | awk '{print $3}')
EXPECTED_LIB="${CANN_HOME}/lib64/libopapi_nn.so"
[ -f "${EXPECTED_LIB}" ] || EXPECTED_LIB="${CANN_HOME}/lib64/libopapi.so"
ACTUAL_REAL=$(realpath "${ACTUAL_LIB}")
EXPECTED_REAL=$(realpath "${EXPECTED_LIB}")
echo "[run.sh] opapi lib -> ${ACTUAL_LIB} (real: ${ACTUAL_REAL}, expect: ${EXPECTED_LIB})"
if [ "${ACTUAL_REAL}" != "${EXPECTED_REAL}" ]; then
    echo "[run.sh][ERROR] loaded opapi lib is not from ${CANN_HOME}, environment is polluted, abort."
    exit 1
fi

# 3. 上板运行(剩余参数透传, 支持 -d <device_id> / --device <device_id> / -c <case_id> / --case <case_id>)
#    完整打屏输出同时记录到 run_<时间戳>.log(tee); 退出码透传用例退出码(供 loop_run/dvfs_run 统计)
RUN_LOG="${SCRIPT_DIR}/run_$(date +%Y%m%d_%H%M%S).log"
echo "[run.sh] console log: ${RUN_LOG}"
set +e
stdbuf -oL "${APP}" "$@" 2>&1 | tee "${RUN_LOG}"
APP_RC=${PIPESTATUS[0]}
exit "${APP_RC}"
