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
    echo "  $0 -- SPC-BND-001-HP         # NPU 单用例执行"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --csv) CSV_MODE="1"; shift ;;
        --help|-h) show_help; exit 0 ;;
        --) shift; while [[ $# -gt 0 ]]; do BIN_ARGS+=("$1"); shift; done ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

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
