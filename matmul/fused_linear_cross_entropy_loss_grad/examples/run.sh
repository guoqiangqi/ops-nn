#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should have received a copy of the License along with
# this program. If not, see <http://opensource.org/licenses/MIT>.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See the root of the software repository for the full text of the License.
# ============================================================================
# fused_linear_cross_entropy_loss_grad aclnn 调用示例 构建与运行脚本（Ascend 950PR/950DT）
#
# 用法（需已安装本算子 run 包，vendor 默认 custom_nn）：
#   bash examples/run.sh
#
# 流程：
#   1. 自动 source CANN 环境（ASCEND_HOME_PATH）与 vendor set_env.bash
#      （缺失 ASCEND_CUSTOM_OPP_PATH 时 op_host/tiling 库加载失败，两段式第二段 ret=561103）
#   2. CMake 构建 examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp
#   3. 运行示例（高性能/省显存两种模式 + CPU FP64 golden 精度校验）
#   4. 全程输出重定向到 examples/run.log（执行证据）
# ============================================================================

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
LOG_FILE="${SCRIPT_DIR}/run.log"

# 全程输出重定向到 run.log（tee 同时保留终端输出）
exec > >(tee "${LOG_FILE}") 2>&1

echo "========================================"
echo "fused_linear_cross_entropy_loss_grad aclnn 示例"
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"

# ---- 依赖检查 ----
command -v cmake > /dev/null || { echo "错误: 未找到 cmake"; exit 1; }
command -v g++ > /dev/null || { echo "错误: 未找到 g++"; exit 1; }

# ---- CANN 环境（ASCEND_HOME_PATH 未设置时按常见路径自动 source） ----
if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "${ASCEND_HOME_PATH:-}" ]; then
    for env_sh in /usr/local/Ascend/ascend-toolkit/set_env.sh \
                  /usr/local/Ascend/cann-9.0.1/set_env.sh \
                  "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
        if [ -f "${env_sh}" ]; then
            echo "source CANN env: ${env_sh}"
            source "${env_sh}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "${ASCEND_HOME_PATH:-}" ]; then
    echo "错误: ASCEND_HOME_PATH 未设置且自动 source 失败"
    echo "      请先 source <CANN 安装路径>/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"

# ---- vendor 环境（ASCEND_CUSTOM_OPP_PATH，缺失时第二段接口 ret=561103） ----
for vendor_env in "${ASCEND_HOME_PATH}"/vendors/*/bin/set_env.bash \
                  "${ASCEND_HOME_PATH}"/opp/vendors/*/bin/set_env.bash; do
    if [ -f "${vendor_env}" ]; then
        echo "source vendor env: ${vendor_env}"
        source "${vendor_env}"
        break
    fi
done
# vendor lib 目录前置 LD_LIBRARY_PATH（运行时 aclnn 符号优先解析 vendors 实现，
# 防官方 libopapi.so 内置同名算子符号劫持——详见 examples/CMakeLists.txt）
for lib_dir in "${ASCEND_HOME_PATH}"/vendors/*/op_api/lib \
               "${ASCEND_HOME_PATH}"/opp/vendors/*/op_api/lib; do
    if [ -d "${lib_dir}" ]; then
        export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH}"
        break
    fi
done
echo "依赖检查完成"
echo ""

# ---- 构建 ----
echo "构建示例..."
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake ..
make -j"$(nproc)"
echo "构建成功: ${BUILD_DIR}/test_aclnn_fused_linear_cross_entropy_loss_grad"
echo ""

# ---- 运行（两种模式 + 精度校验） ----
echo "运行示例..."
./test_aclnn_fused_linear_cross_entropy_loss_grad
echo ""
echo "========================================"
echo "示例运行完成（输出已记录于 ${LOG_FILE}）"
echo "========================================"
