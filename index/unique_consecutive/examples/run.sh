#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# UniqueConsecutive 算子示例一键编译运行脚本：
#   1. aclnn 直调示例（test_aclnn_unique_consecutive.cpp，展平模式 dim=1000，Pre 语义）
#   2. GE IR 构图示例（test_geir_unique_consecutive.cpp，展平模式 axis=1000，Pre 语义）
# 用法：bash run.sh [soc_version]，默认 ascend950；运行输出记录于同目录 run.log

set -e

SOC_VERSION=${1:-ascend950}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "${SCRIPT_DIR}/../../.." && pwd)
LOG_FILE="${SCRIPT_DIR}/run.log"

# 环境初始化：CANN 基础环境 + 自定义算子包（custom_opp）
CANN_ENV=${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.2.0-beta.1}/set_env.sh
CUSTOM_OPP_ENV="${REPO_DIR}/build_out/custom_opp/vendors/custom_nn/bin/set_env.bash"

source "${CANN_ENV}"
if [ -f "${CUSTOM_OPP_ENV}" ]; then
    source "${CUSTOM_OPP_ENV}"
else
    echo "[ERROR] custom opp env not found: ${CUSTOM_OPP_ENV}, build and install op package first."
    exit 1
fi

echo "==== UniqueConsecutive examples run start (soc=${SOC_VERSION}) ===="
echo "REPO_DIR: ${REPO_DIR}"
echo "ASCEND_CUSTOM_OPP_PATH: ${ASCEND_CUSTOM_OPP_PATH}"

cd "${REPO_DIR}"

# 1. aclnn 直调示例（eager 模式，链接 custom_opp 的 libcust_opapi）
echo "---- run aclnn example (eager) ----"
bash build.sh --run_example unique_consecutive eager cust --soc="${SOC_VERSION}"

# 2. GE IR 构图示例（graph 模式）
echo "---- run geir example (graph) ----"
bash build.sh --run_example unique_consecutive graph --soc="${SOC_VERSION}"

echo "==== UniqueConsecutive examples run success ===="
