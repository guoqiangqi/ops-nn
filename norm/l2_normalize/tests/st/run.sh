#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# l2_normalize ST 测试执行脚本（GE IR / registry invoke；本算子无 aclnn 接口）
#
#   bash run.sh --mock          Mock 模式：fixture 生成 + 编译 + CPU golden 自测/对拍/管线演练（无 NPU）
#   bash run.sh --real          Real 模式：GE IR 构图 + registry invoke（需算子包部署 + NPU 可用）
#                                 默认执行迭代一 float16 L0 子集（20 条）；--all 执行全部 30 条
#   bash run.sh --list          打印 30 条 L0 用例清单
#   bash run.sh --filter <子串> 附加用例名过滤（Mock/Real 均可）
#
# 依赖：Mock 需要 python3+numpy；Real 需要 CANN（source set_env.sh）。

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="real"
FILTER=""
EXTRA_ARGS=()

# 编译并行度上限（防止 OOM / 拖垮整机）
JOBS=$(( $(nproc) > 16 ? 16 : $(nproc) ))

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock           Mock 模式（CPU golden 验证，无需 NPU/CANN）"
    echo "  --real           Real 模式（GE IR + registry invoke，默认；需 NPU）"
    echo "  --all            Real 模式执行全部 30 条 L0（默认仅迭代一 float16 子集 20 条）"
    echo "  --filter <子串>  仅执行用例名含子串的用例"
    echo "  --list           打印 L0 用例清单"
    echo "  --help           显示帮助"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock)  MODE="mock";  shift ;;
        --real)  MODE="real";  shift ;;
        --all)   EXTRA_ARGS+=("--all"); shift ;;
        --filter) FILTER="$2"; EXTRA_ARGS+=("--filter" "$2"); shift 2 ;;
        --list)  MODE="list";  shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

check_basic_deps() {
    command -v cmake >/dev/null 2>&1 || { echo "错误: 未找到 cmake"; exit 1; }
    command -v g++   >/dev/null 2>&1 || { echo "错误: 未找到 g++";   exit 1; }
}

if [[ "$MODE" == "list" ]]; then
    check_basic_deps
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
    mkdir -p "${BUILD_DIR}"
    (cd "${BUILD_DIR}" && cmake .. -DUSE_MOCK=ON >/dev/null && make -j"${JOBS}" >/dev/null)
    "${BUILD_DIR}/test_geir_l2_normalize" --list
    exit $?
fi

echo "========================================"
echo "l2_normalize ST 测试（GE IR / registry invoke）"
echo "========================================"
if [[ "$MODE" == "mock" ]]; then
    echo "模式: Mock（CPU golden + 独立参考对拍，无 NPU）"
else
    echo "模式: Real（GE IR 构图 + registry invoke，需 NPU 与算子包部署）"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

check_basic_deps

if [[ "$MODE" == "mock" ]]; then
    # ------------------------------------------------------------------
    # Mock 路径：fixture 生成 → 编译 → 执行
    # ------------------------------------------------------------------
    command -v python3 >/dev/null 2>&1 || { echo "错误: 未找到 python3"; exit 1; }
    python3 -c "import numpy" >/dev/null 2>&1 || { echo "错误: 未找到 numpy（pip install numpy）"; exit 1; }

    BUILD_DIR="${SCRIPT_DIR}/build-mock"
    FIXTURE_DIR="${BUILD_DIR}/fixtures"

    echo "----------------------------------------"
    echo "[1/3] 生成对拍 fixture（numpy FP64 独立参考实现）"
    echo "----------------------------------------"
    python3 "${SCRIPT_DIR}/scripts/gen_l2n_fixture.py" \
        --csv "${SCRIPT_DIR}/testcases/l2_normalize_l0_test_cases.csv" \
        --out "${FIXTURE_DIR}" \
        --dtypes float16

    echo ""
    echo "----------------------------------------"
    echo "[2/3] 编译测试程序（Mock，无 CANN 依赖）"
    echo "----------------------------------------"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake .. -DUSE_MOCK=ON
    make -j"${JOBS}"

    echo ""
    echo "----------------------------------------"
    echo "[3/3] 执行测试（golden 自测 / 对拍 / 比较器 / 管线演练）"
    echo "----------------------------------------"
    ./test_geir_l2_normalize --fixtures "${FIXTURE_DIR}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    exit $?
else
    # ------------------------------------------------------------------
    # Real 路径：GE IR + registry invoke（需 CANN + 算子包部署 + NPU）
    # ------------------------------------------------------------------
    if [[ -z "$ASCEND_HOME_PATH" ]]; then
        echo "错误: ASCEND_HOME_PATH 未设置，请先 source CANN 安装目录下 set_env.sh，例如："
        echo "      source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh"
        exit 1
    fi
    echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"

    BUILD_DIR="${SCRIPT_DIR}/build-real"
    echo ""
    echo "----------------------------------------"
    echo "[1/2] 编译测试程序（Real，链接 GE IR 库）"
    echo "----------------------------------------"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake ..
    make -j"${JOBS}"

    echo ""
    echo "----------------------------------------"
    echo "[2/2] 执行测试（默认迭代一 float16 L0 子集；--all 全量 30 条）"
    echo "----------------------------------------"
    # LD_LIBRARY_PATH 需包含 CANN lib64（set_env.sh 已设置；此处兜底）
    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}"
    ./test_geir_l2_normalize "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    exit $?
fi
