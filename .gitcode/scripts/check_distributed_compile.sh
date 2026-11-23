#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 判断PR是否需要分布式(拆模板)编译：
#   用法：bash check_distributed_compile.sh <soc_version> <pr_file> [is_experimental]
#   1. 复用 scripts/util/parse_compile_changed_files.py（与 check_experimental_pkg.sh 同口径）
#      从 pr_file（变更文件列表，每行一个路径）解析本PR直接影响的算子范围
#   2. 不同soc编译耗时不同，长耗时算子字典按soc区分：生效字典 = 全soc通用字典 + 当前soc专属字典
#   3. 编译范围内的算子命中字典，则输出true（PR需要拆模板分布式编译），否则输出false
#   返回值：结果通过stdout输出true/false，脚本退出码0表示执行成功，非0表示执行错误

set -u
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)

# 全soc通用长耗时算子字典：命中的算子无论什么soc都返回true，其他soc的字典均为其扩展
LONG_COMPILE_OPS_ALL=(
    mat_mul_v3
    quant_batch_matmul_v3
    weight_quant_batch_matmul_v2
    batch_mat_mul_v3
    apply_adam_w_v2
)

# ascend910b/ascend910_93长耗时算子字典（初始经验值，按实测耗时调整）
LONG_COMPILE_OPS_910B=(
    gemm_v3
)
LONG_COMPILE_OPS_910_93=(
    gemm_v3
)
# ascend950
LONG_COMPILE_OPS_950=(
    extend_conv2d
    conv2d_v2
    conv3d_v2
    conv3d_transpose_v2
    quant_conv3d
    conv3d_backprop_input_v2
    add_rms_norm_quant
)

usage() {
    echo "Usage: $0 <soc_version> <pr_file> [is_experimental]" >&2
}

main() {
    if [ "$#" -lt 2 ]; then
        usage
        exit 1
    fi
    local soc=$1
    local pr_file=$2
    local is_experimental=${3:-FALSE}
    if [ ! -f "$pr_file" ]; then
        echo "pr_file not found: $pr_file" >&2
        exit 1
    fi
    pr_file=$(realpath "$pr_file")

    # parse_compile_changed_files.py 需要先执行 PREPROCESS_ONLY 配置生成依赖信息
    # （与 scripts/ci/check_experimental_pkg.sh 的既有口径一致）
    export BASE_PATH=${REPO_ROOT}
    export BUILD_PATH="${BASE_PATH}/build"
    mkdir -p "${BUILD_PATH}"
    cd "${BUILD_PATH}" && rm -f CMakeCache.txt
    cmake -DENABLE_EXPERIMENTAL=${is_experimental} -DPREPROCESS_ONLY=ON .. >/dev/null 2>&1
    cd "${BASE_PATH}"

    local affected_ops
    affected_ops=$(python3 "${BASE_PATH}/scripts/util/parse_compile_changed_files.py" \
        "${pr_file}" "${is_experimental}" 2>/dev/null | tail -n 1) || exit 1
    echo "affected_ops: ${affected_ops}"
    # 输出格式为 "直接影响算子;...:编译依赖算子;..."，取冒号前半部分
    local ops_part="${affected_ops%%:*}"
    if [ -z "${ops_part}" ]; then
        echo "false"
        exit 0
    fi

    # 生效字典 = 全soc通用字典 + 当前soc专属字典
    local -a dict=(${LONG_COMPILE_OPS_ALL[@]+"${LONG_COMPILE_OPS_ALL[@]}"})
    case $(echo "$soc" | tr '[:upper:]' '[:lower:]') in
        ascend910b)
            dict+=(${LONG_COMPILE_OPS_910B[@]+"${LONG_COMPILE_OPS_910B[@]}"})
            ;;
        ascend910_93)
            dict+=(${LONG_COMPILE_OPS_910_93[@]+"${LONG_COMPILE_OPS_910_93[@]}"})
            ;;
        ascend950)
            dict+=(${LONG_COMPILE_OPS_950[@]+"${LONG_COMPILE_OPS_950[@]}"})
            ;;
    esac

    local op
    for op in ${ops_part//;/ }; do
        local d
        for d in "${dict[@]}"; do
            if [ "$op" = "$d" ]; then
                echo "dis_op: $op"
                echo "true"
                exit 0
            fi
        done
    done

    echo "false"
    exit 0
}

main "$@"
