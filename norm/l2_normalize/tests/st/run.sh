#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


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
    echo "  --mock           Mock 模式（CPU golden 验证，无需 NPU/CANN；迭代二全量 L0/L1/L2/probe）"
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
    echo "模式: Mock（迭代二全量：L0 30 + L1 576 + L2 14 + probe 9，CPU golden，无 NPU）"
else
    echo "模式: Real（GE IR 构图 + registry invoke，需 NPU 与算子包部署）"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

check_basic_deps

if [[ "$MODE" == "mock" ]]; then
    # ------------------------------------------------------------------
    # Mock 路径：用例清单 → fixture → 编译 → 全量执行
    # ------------------------------------------------------------------
    command -v python3 >/dev/null 2>&1 || { echo "错误: 未找到 python3"; exit 1; }
    python3 -c "import numpy" >/dev/null 2>&1 || { echo "错误: 未找到 numpy（pip install numpy）"; exit 1; }

    BUILD_DIR="${SCRIPT_DIR}/build-mock"
    FIXTURE_DIR="${BUILD_DIR}/fixtures"

    echo "----------------------------------------"
    echo "[1/4] 生成 ST 用例统一清单（L0/L1/L2/probe 四级，真值源 CSV）"
    echo "----------------------------------------"
    python3 "${SCRIPT_DIR}/scripts/gen_st_cases_manifest.py" \
        --testcases "${SCRIPT_DIR}/testcases" \
        --out "${BUILD_DIR}/st_cases_manifest.tsv"

    echo ""
    echo "----------------------------------------"
    echo "[2/4] 生成对拍 fixture（numpy FP64 独立参考实现；L0 全 dtype + L1 结构代表）"
    echo "----------------------------------------"
    python3 "${SCRIPT_DIR}/scripts/gen_l2n_fixture.py" \
        --levels l0,l1 \
        --dtypes float16,float32 \
        --subset curated \
        --out "${FIXTURE_DIR}"

    echo ""
    echo "----------------------------------------"
    echo "[3/4] 编译测试程序（Mock，无 CANN 依赖）"
    echo "----------------------------------------"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake .. -DUSE_MOCK=ON
    make -j"${JOBS}"

    echo ""
    echo "----------------------------------------"
    echo "[4/4] 执行测试（golden 自测 / 对拍 / 比较器 / L0+L1 管线 / L2 负向 / probe 登记）"
    echo "----------------------------------------"
    ./test_geir_l2_normalize \
        --fixtures "${FIXTURE_DIR}" \
        --manifest "${BUILD_DIR}/st_cases_manifest.tsv" \
        --json-out "${BUILD_DIR}/iter2_mock_results.json" \
        "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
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

    # vendor 自定义算子包环境（GE registry invoke 按此路径发现 ascend950 实现）
    VENDOR_ENV="${ASCEND_HOME_PATH%/}/vendors/custom_nn/bin/set_env.bash"
    if [[ -z "${ASCEND_CUSTOM_OPP_PATH}" && -f "${VENDOR_ENV}" ]]; then
        # shellcheck disable=SC1090
        source "${VENDOR_ENV}"
        echo "ASCEND_CUSTOM_OPP_PATH: ${ASCEND_CUSTOM_OPP_PATH}"
    fi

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
