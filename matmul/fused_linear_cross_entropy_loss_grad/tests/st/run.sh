#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# fused_linear_cross_entropy_loss_grad ST 测试执行脚本（C++ 原生测试）
#
# 用法:
#   bash run.sh --mock          # Mock 模式（CPU golden 自测 + 管线自检，无 NPU，本地可跑）
#   bash run.sh                 # Real 模式（NPU 执行，默认；需已安装算子包）——锚定 52 条
#   bash run.sh --csv           # CSV 驱动全量（Real：TTK L0/L1/L2 514 条 + 锚定 52 条，
#                               #   并行分片；产出 tests/st/results/st_dev_result.json）
#   bash run.sh --mock --csv    # CSV 驱动 Mock 自测（L0/L1 管线自检；L2 显示 SKIP）
#   bash run.sh --torch         # PyTorch 接入测试（Real：CSV L0+L1 508 + 锚定 52，
#                               #   并行分片；产出 tests/st/results/st_torch_result.json）
#   bash run.sh --torch --mock  # PyTorch 通道 CPU golden 自测（--golden-only）
#   bash run.sh -- SPC-BND-004  # 透传 case_id 子串过滤（仅执行匹配用例）
#   bash run.sh -- list         # 列出注册用例
#
# Real 模式前置：
#   1. source /usr/local/Ascend/ascend-toolkit/set_env.sh（ASCEND_HOME_PATH 生效）
#   2. 安装本算子 run 包（ops-nn-a5 仓 build.sh --soc=ascend950 构建产物）
#
# CSV 驱动模式（--csv）编排（黑盒门禁 CSV 全量证据）：
#   1) 锚定 52 条（spec 锚定回归）+ 2) TTK CSV 按索引分片并行（CSV_SHARDS，默认 16）
#   3) 分片 JSONL 汇总为 tests/st/results/st_dev_result.json（case_id 级，route=st_real）
#   4) 全量执行日志归档 tests/st/logs/csv_st_real_full_<TS>.log（case_id 级证据）
#
# PyTorch 模式（--torch）编排（tests/st/torch/，仅支持 Real 模式）：
#   1) 构建 libtorch_adapter.so（torch/ 适配层，ACLNN 两段式封装）
#   2) CPU golden 自测（T1~T9；--mock 时到这一步为止，--golden-only）
#   3) CSV L0+L1（508）+ spec 锚定（52）分片并行执行（TORCH_SHARDS，默认 8）
#   4) 分片 JSONL 汇总为 tests/st/results/st_torch_result.json（route=st_torch）
#   5) 全量执行日志归档 tests/st/logs/torch_st_real_full_<TS>.log
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
CSV_MODE=""
BIN_ARGS=()

show_help() {
    echo "Usage: $0 [OPTIONS] [-- <binary args>]"
    echo ""
    echo "Options:"
    echo "  --mock          Mock 模式（CPU golden 自测，无 NPU/无算子包）"
    echo "  --real          Real 模式（NPU 执行，默认）"
    echo "  --csv           CSV 驱动全量（TTK L0/L1/L2 514 条 + 锚定 52 条；Real 产出 st_dev_result.json）"
    echo "                  可用环境变量 CSV_SHARDS 控制并行分片数（默认 16）"
    echo "  --torch         PyTorch 接入测试（CSV L0+L1 508 + 锚定 52；产出 st_torch_result.json）"
    echo "                  可用环境变量 TORCH_SHARDS 控制并行分片数（默认 8）"
    echo "  --help          显示帮助"
    echo ""
    echo "Binary args（透传给测试程序）:"
    echo "  list            列出注册用例（含来源标注）"
    echo "  <case_id 子串>  过滤执行（如 SPC-BND-004）"
    echo ""
    echo "Examples:"
    echo "  $0 --mock                    # 本地 CPU golden 自测"
    echo "  $0                           # NPU 锚定全量执行（需算子包已安装）"
    echo "  $0 --csv                     # NPU CSV 驱动全量（514 CSV + 52 锚定，并行分片）"
    echo "  $0 --torch                    # NPU PyTorch 接入全量（508 CSV + 52 锚定，并行分片）"
    echo "  $0 --torch --mock            # PyTorch 通道 CPU golden 自测（--golden-only）"
    echo "  $0 -- SPC-BND-001-HP         # NPU 单用例执行"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --csv) CSV_MODE="1"; shift ;;
        --torch) TORCH_MODE="1"; shift ;;
        --help|-h) show_help; exit 0 ;;
        --) shift; while [[ $# -gt 0 ]]; do BIN_ARGS+=("$1"); shift; done ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

# ============================================================================
# PyTorch 接入测试路径（仅支持 Real 模式；--mock 时仅执行 CPU golden 自测）
# ============================================================================
if [ -n "$TORCH_MODE" ]; then
    TORCH_DIR="${SCRIPT_DIR}/torch"
    cd "${TORCH_DIR}"
    TORCH_BUILD_DIR="${TORCH_DIR}/build"
    echo "========================================"
    echo "fused_linear_cross_entropy_loss_grad ST 测试 (PyTorch)"
    echo "========================================"
    echo "工作目录: ${TORCH_DIR}"
    echo "========================================"
    echo ""

    # ---- 依赖检查 ----
    echo "检查依赖..."
    command -v python3 > /dev/null || { echo "错误: 未找到 python3"; exit 1; }
    command -v cmake  > /dev/null || { echo "错误: 未找到 cmake"; exit 1; }
    if ! python3 -c "import torch" 2>/dev/null; then
        echo "错误: 未找到 torch（PyTorch 接入测试需要 torch + torch_npu）"; exit 1
    fi
    if ! python3 -c "import torch_npu" 2>/dev/null; then
        echo "错误: 未找到 torch_npu"; exit 1
    fi
    echo "torch:      $(python3 -c 'import torch; print(torch.__version__)')"
    echo "torch_npu:  $(python3 -c 'import torch_npu; print(torch_npu.__version__)')"

    # CANN 环境（Real 模式需要；--mock 仅 CPU golden 自测可无 CANN）
    if [ -z "$USE_MOCK" ]; then
        if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
            for env_sh in /usr/local/Ascend/ascend-toolkit/set_env.sh \
                          /usr/local/Ascend/cann-9.0.1/set_env.sh \
                          "$HOME/Ascend/ascend-toolkit/set_env.sh"; do
                if [ -f "$env_sh" ]; then
                    echo "未设置 ASCEND_HOME_PATH，自动 source ${env_sh}"
                    source "$env_sh"
                    break
                fi
            done
        fi
        if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
            echo "错误: ASCEND_HOME_PATH 未设置且自动 source 失败"; exit 1
        fi
        echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
        # vendor set_env.bash（P2-6 实测踩坑：缺失 ASCEND_CUSTOM_OPP_PATH 时 op_host/tiling 库
        # 加载失败 → aclnn 两段式第二段 ret=561103）+ vendor lib 目录 LD_LIBRARY_PATH
        for vendor_env in "${ASCEND_HOME_PATH}"/vendors/*/bin/set_env.bash \
                          "${ASCEND_HOME_PATH}"/opp/vendors/*/bin/set_env.bash; do
            if [ -f "$vendor_env" ]; then
                echo "source vendor env: ${vendor_env}"
                source "$vendor_env"
            fi
        done
        for lib_dir in "${ASCEND_HOME_PATH}"/vendors/*/op_api/lib \
                       "${ASCEND_HOME_PATH}"/opp/vendors/*/op_api/lib; do
            if [ -d "$lib_dir" ]; then
                export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH}"
            fi
        done
    fi
    echo "依赖检查完成"
    echo ""

    # ---- 构建 libtorch_adapter.so ----
    echo "创建构建目录: ${TORCH_BUILD_DIR}"
    mkdir -p "${TORCH_BUILD_DIR}"
    cd "${TORCH_BUILD_DIR}"
    TORCH_CMAKE_PREFIX="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
    echo "CMake 配置... (CMAKE_PREFIX_PATH=${TORCH_CMAKE_PREFIX})"
    cmake .. -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_PREFIX}"
    if [ $? -ne 0 ]; then echo "错误: CMake 配置失败"; exit 1; fi
    echo ""
    echo "编译 libtorch_adapter.so..."
    make -j"$(nproc)"
    if [ $? -ne 0 ]; then echo "错误: 编译失败"; exit 1; fi
    echo "编译成功: ${TORCH_BUILD_DIR}/libtorch_adapter.so"
    echo ""

    # ---- --mock：PyTorch 通道仅 CPU golden 自测（无 NPU 路径）----
    if [ -n "$USE_MOCK" ]; then
        echo "========================================"
        echo "执行 PyTorch 通道 CPU golden 自测（--golden-only）"
        echo "========================================"
        cd "${TORCH_DIR}"
        python3 test.py --golden-only
        exit $?
    fi

    # ---- Real：单用例过滤模式（BIN_ARGS 透传，单进程）----
    cd "${TORCH_DIR}"
    if [ ${#BIN_ARGS[@]} -gt 0 ]; then
        echo "========================================"
        echo "执行 PyTorch 测试（单用例过滤: ${BIN_ARGS[*]}）"
        echo "========================================"
        python3 test.py --lib "${TORCH_BUILD_DIR}/libtorch_adapter.so" \
            --case "${BIN_ARGS[0]}"
        exit $?
    fi

    # ---- Real：全量执行（CSV L0+L1 508 + 锚定 52，并行分片）----
    NSHARD="${TORCH_SHARDS:-8}"
    TOTAL_CORES="$(nproc)"
    SHARD_THREADS=$(( TOTAL_CORES / NSHARD > 0 ? TOTAL_CORES / NSHARD : 1 ))
    export OMP_NUM_THREADS="${SHARD_THREADS}"
    export MKL_NUM_THREADS="${SHARD_THREADS}"
    TS="$(date +%Y%m%d_%H%M%S)"
    OUTDIR="${TORCH_BUILD_DIR}/torch_run_${TS}"
    LOGDIR="${SCRIPT_DIR}/logs"
    RESULTS_DIR="${SCRIPT_DIR}/results"
    mkdir -p "${OUTDIR}" "${LOGDIR}" "${RESULTS_DIR}"

    echo "========================================"
    echo "执行 PyTorch 全量测试（${NSHARD} 分片并行，每分片 OMP 线程 ${SHARD_THREADS}）"
    echo "========================================"
    PIDS=()
    PAD_WIDTH=$(( ${#NSHARD} ))
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        python3 test.py --lib "${TORCH_BUILD_DIR}/libtorch_adapter.so" \
            --shard "$k/${NSHARD}" \
            --results-jsonl "${OUTDIR}/shard_${KK}.jsonl" \
            > "${OUTDIR}/shard_${KK}.log" 2>&1 &
        PIDS+=($!)
    done
    SHARD_FAIL=0
    for idx in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$idx]}"; then
            KK="$(printf "%0${PAD_WIDTH}d" "$idx")"
            echo "错误: 分片 ${idx} 执行失败，详见 ${OUTDIR}/shard_${KK}.log"
            tail -20 "${OUTDIR}/shard_${KK}.log"
            SHARD_FAIL=$(( SHARD_FAIL + 1 ))
        fi
    done

    echo "汇总执行日志与结果 JSON..."
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        cat "${OUTDIR}/shard_${KK}.log" >> "${LOGDIR}/torch_st_real_full_${TS}.log"
    done
    MERGE_ARGS=()
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        MERGE_ARGS+=("${OUTDIR}/shard_${KK}.jsonl")
    done
    MERGE_RET=0
    python3 test.py --merge "${RESULTS_DIR}/st_torch_result.json" "${MERGE_ARGS[@]}" \
        || MERGE_RET=$?

    TORCH_TOTAL=$(grep -c '^TORCH_CASE |' "${LOGDIR}/torch_st_real_full_${TS}.log" || true)
    TORCH_PASS=$(grep -c '^TORCH_CASE |.*| passed$' "${LOGDIR}/torch_st_real_full_${TS}.log" || true)
    TORCH_FAIL=$(grep -c '^TORCH_CASE |.*| failed$' "${LOGDIR}/torch_st_real_full_${TS}.log" || true)
    echo "PyTorch 用例: 总计 ${TORCH_TOTAL}, 通过 ${TORCH_PASS}, 失败 ${TORCH_FAIL}"
    echo "执行日志: ${LOGDIR}/torch_st_real_full_${TS}.log"
    echo "结果 JSON: ${RESULTS_DIR}/st_torch_result.json"
    echo ""
    echo "========================================"
    if [ "${SHARD_FAIL}" -eq 0 ] && [ "${MERGE_RET}" -eq 0 ] && [ "${TORCH_FAIL}" -eq 0 ]; then
        echo "PyTorch 全量结果: PASS（${TORCH_PASS} 用例全部通过）"
        echo "========================================"
        exit 0
    fi
    echo "PyTorch 全量结果: FAIL（分片失败 ${SHARD_FAIL}，用例失败 ${TORCH_FAIL}——详见执行日志）"
    echo "========================================"
    exit 1
fi

# ============================================================================
# 以下为 C++ 原生测试路径（默认；--torch 分支已在上方处理并退出）
# ============================================================================

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "fused_linear_cross_entropy_loss_grad ST 测试 (C++)"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "模式: Mock (CPU golden 自测 + 管线自检)"
else
    echo "模式: Real (NPU aclnn 两段式 + CPU golden 对拍)"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

# ---- 依赖检查 ----
echo "检查依赖..."
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到 cmake"; exit 1
fi
if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"; exit 1
fi

# Real 模式：CANN 环境检查（未设置时尝试常见路径自动 source）
if [ -z "$USE_MOCK" ]; then
    if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
        for env_sh in /usr/local/Ascend/ascend-toolkit/set_env.sh \
                      /usr/local/Ascend/cann-9.1.0/set_env.sh \
                      "$HOME/Ascend/ascend-toolkit/set_env.sh"; do
            if [ -f "$env_sh" ]; then
                echo "未设置 ASCEND_HOME_PATH，自动 source ${env_sh}"
                source "$env_sh"
                break
            fi
        done
    fi
    if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
        echo "错误: ASCEND_HOME_PATH 未设置且自动 source 失败"
        echo "      请先 source <CANN 安装路径>/ascend-toolkit/set_env.sh"
        exit 1
    fi
    echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
    # 算子包检查（警告不阻断：错误信息由 CMake/运行时给出）；兼容新布局 ${ASCEND_HOME_PATH}/vendors/*
    # 与旧布局 ${ASCEND_HOME_PATH}/opp/vendors/*（P2-4 实测 CANN 9.0.x opp 独立于 toolkit root）
    op_hdr_found=""
    for hdr in "${ASCEND_HOME_PATH}"/vendors/*/op_api/include/aclnn_fused_linear_cross_entropy_loss_grad.h \
               "${ASCEND_HOME_PATH}"/opp/vendors/*/op_api/include/aclnn_fused_linear_cross_entropy_loss_grad.h; do
        if [ -f "$hdr" ]; then op_hdr_found="$hdr"; break; fi
    done
    if [ -z "$op_hdr_found" ]; then
        echo "警告: 未在 vendors/*/op_api/include 或 opp/vendors/*/op_api/include 下找到算子头文件"
        echo "      Real 模式需先构建并安装本算子 run 包（ops-nn-a5 仓 build.sh --soc=ascend950）"
        echo "      如仅需验证测试框架，请使用: $0 --mock"
    fi
    # vendor 库目录加入 LD_LIBRARY_PATH（libcust_opapi.so 运行时加载；新旧布局兼容）
    for lib_dir in "${ASCEND_HOME_PATH}"/vendors/*/op_api/lib "${ASCEND_HOME_PATH}"/opp/vendors/*/op_api/lib; do
        if [ -d "$lib_dir" ]; then
            export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH}"
        fi
    done
    # vendor set_env.bash（P2-6 实测踩坑：缺失 ASCEND_CUSTOM_OPP_PATH 时 op_host/tiling 库
    # 加载失败 → aclnn 两段式第二段 ret=561103；官方安装器 requirement 要求 source）
    for vendor_env in "${ASCEND_HOME_PATH}"/vendors/*/bin/set_env.bash \
                      "${ASCEND_HOME_PATH}"/opp/vendors/*/bin/set_env.bash; do
        if [ -f "$vendor_env" ]; then
            echo "source vendor env: ${vendor_env}"
            source "$vendor_env"
        fi
    done
fi
echo "依赖检查完成"
echo ""

# ---- 编译 ----
echo "创建构建目录: ${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "CMake 配置..."
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi
if [ $? -ne 0 ]; then
    echo "错误: CMake 配置失败"; exit 1
fi

echo ""
echo "编译测试程序..."
make -j"$(nproc)"
if [ $? -ne 0 ]; then
    echo "错误: 编译失败"; exit 1
fi
echo "编译成功"
echo ""

# ---- 执行 ----
if [ -n "$CSV_MODE" ]; then
    # ================= CSV 驱动全量（黑盒门禁 CSV 全量证据）=================
    # Real：锚定 52（单进程）+ TTK CSV 514（分片并行）→ JSONL 片段 → st_dev_result.json
    # Mock：L0/L1 管线自检（串行单进程即可，无 NPU）；L2 行显示 SKIP（NPU 阶段断言）
    BIN="./test_aclnn_fused_linear_cross_entropy_loss_grad"
    if [ ! -x "$BIN" ]; then
        echo "错误: 未找到测试程序 $BIN"; exit 1
    fi
    echo "========================================"
    echo "执行测试（CSV 驱动模式）"
    echo "========================================"
    if [ -n "$USE_MOCK" ]; then
        # ---- Mock：串行全量管线自检（L2 SKIP 不计失败）----
        if ! "$BIN" --csv --results-jsonl "${BUILD_DIR}/csv_mock.jsonl" "${BIN_ARGS[@]}"; then
            echo "错误: CSV Mock 自测失败"
            exit 1
        fi
        exit 0
    fi

    # ---- Real 编排 ----
    NSHARD="${CSV_SHARDS:-16}"
    TS="$(date +%Y%m%d_%H%M%S)"
    OUTDIR="${BUILD_DIR}/csv_run_${TS}"
    LOGDIR="${SCRIPT_DIR}/logs"
    RESULTS_DIR="${SCRIPT_DIR}/results"
    mkdir -p "${OUTDIR}" "${LOGDIR}" "${RESULTS_DIR}"

    echo "[1/4] 锚定用例回归（52 条，单进程）..."
    if ! "$BIN" --results-jsonl "${OUTDIR}/anchored.jsonl" > "${OUTDIR}/anchored.log" 2>&1; then
        echo "错误: 锚定用例回归失败，详见 ${OUTDIR}/anchored.log"
        tail -30 "${OUTDIR}/anchored.log"
        exit 1
    fi
    echo "锚定 52 条 PASS"

    echo "[2/4] TTK CSV 分片并行执行（${NSHARD} 分片）..."
    PIDS=()
    PAD_WIDTH=$(( ${#NSHARD} ))
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        "$BIN" --csv --shard "$k/${NSHARD}" \
            --results-jsonl "${OUTDIR}/shard_${KK}.jsonl" \
            > "${OUTDIR}/shard_${KK}.log" 2>&1 &
        PIDS+=($!)
    done
    SHARD_FAIL=0
    for idx in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$idx]}"; then
            echo "错误: 分片 ${idx} 执行失败，详见 ${OUTDIR}/shard_$(printf "%0${PAD_WIDTH}d" "$idx").log"
            tail -20 "${OUTDIR}/shard_$(printf "%0${PAD_WIDTH}d" "$idx").log"
            SHARD_FAIL=$((SHARD_FAIL + 1))
        fi
    done

    echo "[3/4] 汇总执行日志与结果 JSON..."
    cat "${OUTDIR}/anchored.log" > "${LOGDIR}/csv_st_real_full_${TS}.log"
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        cat "${OUTDIR}/shard_${KK}.log" >> "${LOGDIR}/csv_st_real_full_${TS}.log"
    done
    MERGE_ARGS=("${OUTDIR}/anchored.jsonl")
    for ((k = 0; k < NSHARD; ++k)); do
        KK="$(printf "%0${PAD_WIDTH}d" "$k")"
        MERGE_ARGS+=("${OUTDIR}/shard_${KK}.jsonl")
    done
    MERGE_RET=0
    "$BIN" --merge-jsonl "${RESULTS_DIR}/st_dev_result.json" "${MERGE_ARGS[@]}" || MERGE_RET=$?

    echo "[4/4] 结果统计..."
    CSV_TOTAL=$(grep -c '^CSV_CASE |' "${LOGDIR}/csv_st_real_full_${TS}.log" || true)
    CSV_PASS=$(grep -c '^CSV_CASE |.*| passed |' "${LOGDIR}/csv_st_real_full_${TS}.log" || true)
    CSV_FAIL=$(grep -c '^CSV_CASE |.*| failed |' "${LOGDIR}/csv_st_real_full_${TS}.log" || true)
    echo "CSV 用例: 总计 ${CSV_TOTAL}, 通过 ${CSV_PASS}, 失败 ${CSV_FAIL}"
    echo "执行日志: ${LOGDIR}/csv_st_real_full_${TS}.log"
    echo "结果 JSON: ${RESULTS_DIR}/st_dev_result.json"
    echo ""
    echo "========================================"
    if [ "${SHARD_FAIL}" -eq 0 ] && [ "${MERGE_RET}" -eq 0 ] && [ "${CSV_FAIL}" -eq 0 ]; then
        echo "CSV 驱动全量结果: PASS（52 锚定 + ${CSV_PASS} CSV 用例全部通过）"
        echo "========================================"
        exit 0
    fi
    echo "CSV 驱动全量结果: FAIL（分片失败 ${SHARD_FAIL}，CSV 失败 ${CSV_FAIL}——详见执行日志）"
    echo "========================================"
    exit 1
fi

echo "========================================"
echo "执行测试"
echo "========================================"
if [ ${#BIN_ARGS[@]} -gt 0 ]; then
    ./test_aclnn_fused_linear_cross_entropy_loss_grad "${BIN_ARGS[@]}"
else
    ./test_aclnn_fused_linear_cross_entropy_loss_grad
fi
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "测试结果: PASS"
else
    echo "测试结果: FAIL"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
