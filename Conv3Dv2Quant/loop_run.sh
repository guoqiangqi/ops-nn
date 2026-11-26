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

# Conv3Dv2Quant 逐核屏蔽(loop_run.sh)验证脚本(int8 反量化 conv3dv2, NDHWC 输出)
#
# 目标环境执行流程:
#   0. 设置 CANN 环境变量(source /path/to/cann/set_env.sh);
#   1. 全核正常执行 Conv3Dv2Quant 用例;
#   2. 屏蔽 core 0 -> 执行 -> 开 core 0 + 关 core 1 -> 执行 -> ... -> 开 core 34 + 关 core 35 -> 执行 -> 开 core 35 -> 结束;
#   3. 结束后在日志中汇总每个配置的 FINAL 结果, 并记录屏蔽哪些核时 FINAL 结果为 PASS.
#
# 核屏蔽/恢复命令(--aic_switch 0=屏蔽对应核, 1=打开对应核):
#   msnpureport config --set -d ${DEV_ID} --aic_switch 0 --coreid=<N>   # 屏蔽核 N
#   msnpureport config --set -d ${DEV_ID} --aic_switch 1 --coreid=<N>   # 打开核 N
#
# 用法:
#   bash loop_run.sh [-d <device_id>] [-c <case_id>]     # device id 默认 0; case id 0..5(六条 int8 反量化用例), 默认 0
#   CORE_LIST="0 1 2" bash loop_run.sh                  # 环境变量覆盖核列表(默认 0..35, 用于小规模验证)
#
# 说明:
#   - 所有日志与 error 点信息统一记录在 loop_run_<时间戳>.log 中;
#   - 某轮用例 FAIL 不会中止流程(正是待捕获的现象), 会记录并继续下一核;
#   - 屏蔽/切换命令失败则中止; 脚本中断(EXIT trap)时会自动恢复当前被屏蔽的核;
#   - 每轮用例有超时保护(CASE_TIMEOUT, 默认 1800 秒), 超时计为 FAIL;
#   - 完整流程 = 1 次全核 + 36 次屏蔽测试, 耗时较长, 建议在 tmux/nohup 下执行;
#   - 容器内执行时需设 MSN_EXTRA_ARGS="--docker"(msnpureport 要求);
#   - 依赖目标机 libopapi.so 已包含 NDHWC 输出放开能力(见工程 README 第 2 节);
#   - 目标机无编译器时用预编译模式: sudo -E env PREBUILT=1 bash loop_run.sh ...
#     (sudo 会重置环境变量, 需 -E 保留 ASCEND_TOOLKIT_HOME, 并经 env 显式传入 PREBUILT).

set -u

DEV_ID=0
CASE_ID=0    # 用例编号(透传给可执行文件的 -c 参数, 0..5 对应 ttk_kernel_conv3d_int8_dequant.csv 六条用例), 默认 case 0
MAX_LOOP_NUM=4    # 多轮收敛最大轮数(每轮以上一轮"屏蔽后不复现"候选列表为输入, 收敛到 1 个核或达上限停止; 防死循环, 不作为命令行参数)
FAIL_FAST=1       # 每核测试发现 FAIL 即停止该核剩余轮次(向用例传 --fail-fast, 快速排除复现核), 0=关闭
CORE_MAX=35
CASE_TIMEOUT=${CASE_TIMEOUT:-1800}
MSNPUREPORT=${MSNPUREPORT:-$(command -v msnpureport 2>/dev/null || echo /usr/local/Ascend/driver/tools/msnpureport)}
# 可选: 环境变量 MSN_EXTRA_ARGS 为 msnpureport 追加额外参数(如在容器内执行时设为 "--docker")
MSN_EXTRA_ARGS=${MSN_EXTRA_ARGS:-}

# ------------------------- 参数解析 -------------------------
while [ $# -ge 1 ]; do
    case "$1" in
        -d|--device)
            [ $# -ge 2 ] || { echo "[loop_run][ERROR] option $1 requires a value"; exit 1; }
            DEV_ID="$2"; shift 2 ;;
        -c|--case)
            [ $# -ge 2 ] || { echo "[loop_run][ERROR] option $1 requires a value"; exit 1; }
            CASE_ID="$2"; shift 2 ;;
        --core-list)
            [ $# -ge 2 ] || { echo "[loop_run][ERROR] option $1 requires a value"; exit 1; }
            CORE_LIST_ARG="$2"; shift 2 ;;
        -h|--help)
            sed -n '12,36p' "$0"; exit 0 ;;
        *)
            echo "[loop_run][ERROR] unknown argument: $1 (usage: bash loop_run.sh [-d <device_id>] [-c <case_id>] [--core-list \"<id1 id2 ...>\"])"; exit 1 ;;
    esac
done

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
APP=${SCRIPT_DIR}/build/conv3dquant_test
LOG_FILE="loop_run_$(date +%Y%m%d_%H%M%S).log"
CURRENT_MASKED_CORE=""

# ------------------------- 日志: 全部输出(含用例 stdout/stderr 与 err.log 内容)进同一个 log -------------------------
exec > >(tee -a "${LOG_FILE}") 2>&1

# ------------------------- 中断保护: 退出前恢复被屏蔽的核 -------------------------
cleanup()
{
    if [ -n "${CURRENT_MASKED_CORE}" ]; then
        echo "[loop_run] EXIT trap: restoring masked core ${CURRENT_MASKED_CORE} ..."
        "${MSNPUREPORT}" config --set -d "${DEV_ID}" --aic_switch 1 --coreid="${CURRENT_MASKED_CORE}" ${MSN_EXTRA_ARGS} || \
            echo "[loop_run][ERROR] auto restore core ${CURRENT_MASKED_CORE} failed, MANUAL RECOVERY REQUIRED"
        CURRENT_MASKED_CORE=""
    fi
}
trap cleanup EXIT

# ------------------------- 前置检查 -------------------------
if [ ! -x "${MSNPUREPORT}" ]; then
    echo "[loop_run][ERROR] msnpureport not found: ${MSNPUREPORT}"
    exit 1
fi
if [ "$(id -u)" -ne 0 ]; then
    echo "[loop_run][ERROR] msnpureport --set requires root user"
    exit 1
fi
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "[loop_run][ERROR] ASCEND_TOOLKIT_HOME is empty, CANN environment not loaded."
    echo "  Run `source /path/to/cann/set_env.sh` first."
    exit 1
fi

# 编译保证(增量): 源码有更新时自动重编; PREBUILT=1 时跳过(目标机无编译器, 使用随包二进制)
if [ "${PREBUILT:-0}" -eq 1 ]; then
    echo "[loop_run] PREBUILT=1, skip build (prebuilt binary from compile environment)"
    if [ ! -x "${APP}" ]; then
        echo "[loop_run][ERROR] ${APP} not found or not executable, prebuilt package incomplete."
        exit 1
    fi
else
    echo "[loop_run] ensuring conv3dquant_test is up-to-date ..."
    mkdir -p "${SCRIPT_DIR}/build"
    (cd "${SCRIPT_DIR}/build" && cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DCANN_HOME="${ASCEND_TOOLKIT_HOME}") || exit 1
    cmake --build "${SCRIPT_DIR}/build" -j || exit 1
fi

# 环境自检: 可执行文件实际加载的 libopapi.so 必须来自当前 ASCEND_TOOLKIT_HOME(防多版本 CANN 串扰导致无效测试)
ACTUAL_REAL=$(realpath "$(ldd "${APP}" | grep "libopapi.so" | awk '{print $3}')")
EXPECTED_REAL=$(realpath "${ASCEND_TOOLKIT_HOME}/lib64/libopapi.so")
if [ "${ACTUAL_REAL}" != "${EXPECTED_REAL}" ]; then
    echo "[loop_run][ERROR] loaded libopapi.so (${ACTUAL_REAL}) is not from ASCEND_TOOLKIT_HOME (${EXPECTED_REAL})."
    echo "  CANN environment mismatch, abort. Please source the correct cann set_env.sh."
    exit 1
fi

# ------------------------- 结果记录 -------------------------
declare -a CFG_LABELS CFG_RESULTS
record_result()
{
    CFG_LABELS+=("$1")
    CFG_RESULTS+=("$2")
}

# ------------------------- 功能函数 -------------------------
run_case()
{
    local label="$1"
    echo ""
    echo "================ [${label}] run: conv3dquant_test -d ${DEV_ID} -c ${CASE_ID} ================"
    if timeout "${CASE_TIMEOUT}" "${APP}" -d "${DEV_ID}" -c "${CASE_ID}" ${FAIL_FAST_ARGS}; then
        echo "[${label}] FINAL: PASS"
        record_result "${label}" "PASS"
        return 0
    else
        local rc=$?
        if [ "${rc}" -eq 124 ]; then
            echo "[${label}] FINAL: FAIL (timeout after ${CASE_TIMEOUT}s)"
        else
            echo "[${label}] FINAL: FAIL (exit code ${rc})"
        fi
        record_result "${label}" "FAIL"
        return 1
    fi
}

collect_errlog()
{
    # 用例 FAIL 时会在当前目录生成 err.log(全部不一致条目, NDHWC 坐标), 归并进主 log 并另存独立副本
    local label="$1"
    if [ -f err.log ]; then
        echo "---- [${label}] err.log content (all inconsistent elements) ----"
        cat err.log
        mv err.log "err_${label}.log"
        echo "[loop_run] [${label}] inconsistent elements also saved to err_${label}.log"
    fi
}

mask_core()
{
    local coreid="$1"
    echo "[loop_run] mask core ${coreid}: ${MSNPUREPORT} config --set -d ${DEV_ID} --aic_switch 0 --coreid=${coreid}"
    if ! "${MSNPUREPORT}" config --set -d "${DEV_ID}" --aic_switch 0 --coreid="${coreid}" ${MSN_EXTRA_ARGS}; then
        echo "[loop_run][ERROR] mask core ${coreid} failed (e.g. pg down core not supported), skip this core"
        return 1
    fi
    CURRENT_MASKED_CORE="${coreid}"
    return 0
}

unmask_core()
{
    local coreid="$1"
    echo "[loop_run] unmask core ${coreid}: ${MSNPUREPORT} config --set -d ${DEV_ID} --aic_switch 1 --coreid=${coreid}"
    if ! "${MSNPUREPORT}" config --set -d "${DEV_ID}" --aic_switch 1 --coreid="${coreid}" ${MSN_EXTRA_ARGS}; then
        echo "[loop_run][ERROR] unmask core ${coreid} failed !!! MANUAL RECOVERY REQUIRED"
        return 1
    fi
    CURRENT_MASKED_CORE=""
    return 0
}

# ------------------------- 主流程 -------------------------
echo "[loop_run] start at $(date '+%F %T'), device=${DEV_ID}, case_id=${CASE_ID}, log=${LOG_FILE}"
echo "[loop_run] msnpureport: ${MSNPUREPORT}"
echo "[loop_run] case: ${APP} -c ${CASE_ID} (timeout ${CASE_TIMEOUT}s per run)"

# fail-fast 参数拼装
FAIL_FAST_ARGS=""
[ "${FAIL_FAST}" -eq 1 ] && FAIL_FAST_ARGS="--fail-fast"

# 阶段 1: 全核正常执行(环境 sanity, 仅一次, 不参与多轮迭代)
run_case "all-cores"
collect_errlog "all-cores"

# 阶段 2: 多轮迭代收敛找坏核
# 每一轮对候选核列表逐核屏蔽测试(屏蔽 -> 执行 -> 连续切换至下一个);
# 某核屏蔽失败(如 pg down 核不支持屏蔽)记为 SKIP 并继续后续核; 恢复失败则中止(设备状态异常);
# 轮结束收集"屏蔽后不复现(本轮 PASS)"的核作为下一轮候选列表:
#   候选数 1 -> 问题核锁定; 候选数 0 -> 本轮无复现线索; 达到 MAX_LOOP_NUM -> 报告未收敛候选.
# 判定依据: 问题核被屏蔽后其缺陷不在计算路径, 必然"不复现", 故候选列表必含问题核, 收敛到 1 即锁定.
ROUND=0
CUR_CORES="${CORE_LIST_ARG:-${CORE_LIST:-$(seq 0 "${CORE_MAX}")}}"
while true; do
    ROUND=$((ROUND + 1))
    echo ""
    echo "######################## ROUND ${ROUND}/${MAX_LOOP_NUM}: candidate cores = ${CUR_CORES} ########################"
    # 轮内记录清空(all-cores 结果不参与候选收集)
    CFG_LABELS=()
    CFG_RESULTS=()
    prev=""
    for coreid in ${CUR_CORES}; do
        if [ -n "${prev}" ]; then
            # 连续切换: 先恢复上一个核, 再屏蔽当前核
            unmask_core "${prev}" || exit 1
        fi
        if mask_core "${coreid}"; then
            run_case "core-${coreid}"
            collect_errlog "core-${coreid}"
            prev="${coreid}"
        else
            record_result "core-${coreid}" "SKIP"
            prev=""
        fi
    done
    # 轮结束: 打开最后一个被屏蔽的核
    if [ -n "${prev}" ]; then
        unmask_core "${prev}" || true
    fi

    # 本轮汇总
    echo ""
    echo "==================== SUMMARY (ROUND ${ROUND}) ===================="
    printf "%-12s | %-6s\n" "config" "final"
    printf "%-12s-+-%-6s\n" "------------" "------"
    for i in "${!CFG_LABELS[@]}"; do
        printf "%-12s | %-6s\n" "${CFG_LABELS[$i]}" "${CFG_RESULTS[$i]}"
    done
    pass_list=""
    fail_list=""
    skip_list=""
    for i in "${!CFG_LABELS[@]}"; do
        case "${CFG_LABELS[$i]}" in
            core-*)
                case "${CFG_RESULTS[$i]}" in
                    PASS) pass_list="${pass_list} ${CFG_LABELS[$i]#core-}" ;;
                    FAIL) fail_list="${fail_list} ${CFG_LABELS[$i]#core-}" ;;
                    SKIP) skip_list="${skip_list} ${CFG_LABELS[$i]#core-}" ;;
                esac
                ;;
        esac
    done
    echo "------------------------------------------------"
    echo "ROUND ${ROUND} masked cores with FINAL PASS:${pass_list:- (none)}"
    echo "ROUND ${ROUND} masked cores with FINAL FAIL:${fail_list:- (none)}"
    echo "ROUND ${ROUND} masked cores SKIPPED (mask failed, e.g. pg down):${skip_list:- (none)}"

    # 候选收敛判断
    NEXT_CORES="${pass_list}"
    CAND_COUNT=$(echo "${NEXT_CORES}" | wc -w)
    if [ "${CAND_COUNT}" -eq 0 ]; then
        echo "[loop_run] ROUND ${ROUND}: no masked-core passed (issue not reproduced or bad core skipped), no candidate, stop."
        break
    fi
    if [ "${CAND_COUNT}" -eq 1 ]; then
        echo "[loop_run] ROUND ${ROUND}: BAD CORE LOCKED -> core ${NEXT_CORES} (masking it -> issue not reproduced)"
        break
    fi
    if [ "${ROUND}" -ge "${MAX_LOOP_NUM}" ]; then
        echo "[loop_run] ROUND ${ROUND}: MAX_LOOP_NUM(${MAX_LOOP_NUM}) reached, candidates not converged:${NEXT_CORES}"
        break
    fi
    echo "[loop_run] ROUND ${ROUND}: ${CAND_COUNT} candidates remain, auto start next round with:${NEXT_CORES}"
    CUR_CORES="${NEXT_CORES}"
done

echo "[loop_run] finished at $(date '+%F %T'), all logs in ${LOG_FILE}"
