#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# aicore_stl_detect 电压扫描诊断脚本-固定时长模式(aic_stl_scan_timed.sh)
# 独立于 SoftmaxAndAll/Conv3D 测试工程, 仅依赖 CANN 包中的 asys 工具与 lptest 调压工具.
#
# 流程:
#   1. 用 lptest<device_id>d0/d1 将 aic 电压调整到 START_VOLT;
#   2. 对每个电压档位(START_VOLT 起, 步进 VOLT_STEP, 上界含 MAX_VOLT):
#      a. 在 DURATION_SEC 时间窗内循环执行 asys diagnose -r aicore_stl_detect, 并累计统计输出中的 Warn 行数
#         (asys 诊断输出目录按档位隔离: --output=${LOG_PATH}/v<volt>;
#          stl 检测发现 Warn 即停, Warn 轮耗时短于 Pass 轮, 固定时长使各档压测时间一致, 计数按时间归一;
#          时间窗耗尽后不再起新轮, 已开始的轮次跑完为止; 每档至少完整执行一轮(do-while 保底));
#      b. 用 grep -rn AML ${AML_LOG_DIR} 抓取 Warn 相关日志信息;
#      c. 删除 ${AML_LOG_DIR}/plog 日志;
#   3. 结束后恢复 RESTORE_VOLT 并输出各档位 Warn 统计表.
#
# 用法(先按下方常量区修改实际路径, 并 source CANN 环境):
#   bash aic_stl_scan.sh [-d <device_id>] [--run <count>]
#     device_id 默认 0(常量区 DEVICE_ID), 可被 -d 命令行选项覆盖;
#     --run 控制整体流程循环次数(默认 1): 每次整体循环完整执行一遍全部电压档位扫描,
#     各档位的 asys 执行次数与 Warn 计数跨循环累计(统计表反映累计值);
#     asys 从 CANN 包定位(优先环境变量 ASYS 覆盖, 其次 ${ASCEND_TOOLKIT_HOME}/tools/
#     ascend_system_advisor/asys/asys, 最后 PATH); lptest 按 device_id 命名并前置检查存在.
#   注意: asys diagnose 不能在 VM/docker 中执行, 需在物理机环境运行.

set -u

# ==================== 可配置常量(按实际环境修改) ====================
START_VOLT=750                       # 起始 aic 电压(mV)
VOLT_STEP=10                         # 升压步长(mV)
MAX_VOLT=820                         # 升压上界(mV, 含)
DURATION_SEC=300                     # 每档电压压测时长(秒): 时间窗内循环执行 asys, 窗满不再起新轮, 每档至少完整一轮
DEVICE_ID=0                         # device id(默认值, 可被 -d 命令行选项覆盖; 同时用于 asys -d= 与 lptest 命名)
RESTORE_VOLT=840                    # 结束/调压失败/中断时恢复的正常工作电压(mV)
TOOL_DIR="/path/to/tool"            # lptest<device_id>d0/d1 工具目录
LOG_PATH="./logpath"                # 日志根目录(主 log 与 asys --output 均在此)
AML_LOG_DIR="/root/ascend/log/debug" # AML Warn 日志目录(grep 对象), 其下 plog 每档删除
WARN_PATTERN="Warn"                  # asys 输出中 Warn 行的匹配模式
# ====================================================================

RUN_COUNT=1  # 整体流程循环次数(默认 1, 可被 --run 命令行选项覆盖)

# ------------------------- 参数解析: -d <device_id> / --run <count> -------------------------
while [ $# -ge 1 ]; do
    case "$1" in
        -d|--device)
            [ $# -ge 2 ] || { echo "[scan][ERROR] option $1 requires a value"; exit 1; }
            [[ "$2" =~ ^[0-9]+$ ]] || { echo "[scan][ERROR] invalid device id: $2 (expected a non-negative integer)"; exit 1; }
            DEVICE_ID="$2"; shift 2 ;;
        --run)
            [ $# -ge 2 ] || { echo "[scan][ERROR] option $1 requires a value"; exit 1; }
            [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "[scan][ERROR] invalid run count: $2 (expected a positive integer)"; exit 1; }
            RUN_COUNT="$2"; shift 2 ;;
        -h|--help)
            sed -n '12,35p' "$0"; exit 0 ;;
        *)
            echo "[scan][ERROR] unknown argument: $1 (usage: bash aic_stl_scan.sh [-d <device_id>] [--run <count>])"; exit 1 ;;
    esac
done

# ------------------------- 中断保护: 退出前恢复正常电压 -------------------------
RESTORE_DONE=0
restore_init()
{
    echo "[scan] restore voltage to ${RESTORE_VOLT} ..."
    if ! set_voltage "${RESTORE_VOLT}"; then
        echo "[scan][ERROR] restore to ${RESTORE_VOLT} failed, MANUAL CHECK REQUIRED"
    fi
    RESTORE_DONE=1
}
on_exit()
{
    if [ "${RESTORE_DONE}" -eq 0 ]; then
        echo "[scan] EXIT trap triggered, restoring voltage ..."
        restore_init
    fi
}
trap on_exit EXIT

# ------------------------- 功能函数 -------------------------
set_voltage()
{
    local volt="$1"
    echo "[scan] set aic voltage to ${volt}: lptest${DEVICE_ID}d0 ${volt} && lptest${DEVICE_ID}d1 ${volt}"
    (cd "${TOOL_DIR}" && ./lptest${DEVICE_ID}d0 dvfsaic 0 0 1650 "${volt}") || { echo "[scan][ERROR] lptest${DEVICE_ID}d0 failed"; return 1; }
    (cd "${TOOL_DIR}" && ./lptest${DEVICE_ID}d1 dvfsaic 0 0 1650 "${volt}") || { echo "[scan][ERROR] lptest${DEVICE_ID}d1 failed"; return 1; }
    return 0
}

WARN_CNT=0  # 最近一次 asys diagnose 的 Warn 行数(全局传出)
run_asys_once()
{
    # 执行一次 asys diagnose, 输出打印进主 log, Warn 行数通过全局变量 WARN_CNT 传出;
    # asys 在非终端环境仍输出旋转进度符(- \ | /, 以 \r 原地刷新), 捕获时会展开为大量行,
    # 此处过滤: \r 转换行 + 删除仅含单个旋转符的行(不影响诊断正文与 Warn 统计)
    local out rc
    out=$("${ASYS}" diagnose -r aicore_stl_detect -d="${DEVICE_ID}" --output="$1" 2>&1 \
        | tr '\r' '\n' | sed -E '/^[[:space:]]*[-\\\/|][[:space:]]*$/d')
    rc=$?
    if [ "${rc}" -ne 0 ]; then
        echo "[scan][WARN] asys diagnose exited with code ${rc}"
    fi
    echo "${out}"
    WARN_CNT=$(echo "${out}" | grep -c "${WARN_PATTERN}" || true)
}

# ------------------------- 前置检查 -------------------------
# asys 定位: 环境变量 ASYS > CANN 包内 > PATH
if [ -z "${ASYS:-}" ]; then
    if [ -n "${ASCEND_TOOLKIT_HOME:-}" ] && [ -x "${ASCEND_TOOLKIT_HOME}/tools/ascend_system_advisor/asys/asys" ]; then
        ASYS="${ASCEND_TOOLKIT_HOME}/tools/ascend_system_advisor/asys/asys"
    elif command -v asys > /dev/null 2>&1; then
        ASYS="$(command -v asys)"
    else
        echo "[scan][ERROR] asys not found, please source CANN environment (set_env.sh) first."
        exit 1
    fi
fi
if [ ! -x "${ASYS}" ]; then
    echo "[scan][ERROR] asys not executable: ${ASYS}"
    exit 1
fi
# lptest 工具存在性(按 device_id 命名)
if [ ! -x "${TOOL_DIR}/lptest${DEVICE_ID}d0" ] || [ ! -x "${TOOL_DIR}/lptest${DEVICE_ID}d1" ]; then
    echo "[scan][ERROR] lptest tools for device ${DEVICE_ID} not found in ${TOOL_DIR}:"
    echo "  need: lptest${DEVICE_ID}d0 and lptest${DEVICE_ID}d1"
    echo "  existing: $(ls "${TOOL_DIR}" 2>/dev/null | grep -E "lptest.*d[01]$" | tr '\n' ' ')"
    exit 1
fi

# 日志目录与主 log(所有打屏信息重定向到主 log)
mkdir -p "${LOG_PATH}"
MAIN_LOG="${LOG_PATH}/aic_stl_scan_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

echo "[scan] start at $(date '+%F %T')"
echo "[scan] voltages: ${START_VOLT}..${MAX_VOLT} step ${VOLT_STEP}, duration per volt: ${DURATION_SEC}s"
echo "[scan] device_id=${DEVICE_ID}, asys=${ASYS}, tool_dir=${TOOL_DIR}"
echo "[scan] aml_log_dir=${AML_LOG_DIR}, main log: ${MAIN_LOG}"

# ------------------------- 主流程 -------------------------
VOLTS=()
for ((v = START_VOLT; v <= MAX_VOLT; v += VOLT_STEP)); do
    VOLTS+=("${v}")
done

declare -A WARN_ACC RUNS_ACC DUR_ACC  # 各档位跨整体循环的累计统计(key=电压值)
for run in $(seq 1 "${RUN_COUNT}"); do
echo ""
echo "======================== RUN ${run}/${RUN_COUNT} ========================"
declare -A RUN_WARN RUN_RUNS RUN_DUR  # 当轮各档位 Warn 数/实测轮数/实际时长(key=电压值, 每轮重置)
for volt in "${VOLTS[@]}"; do
    echo ""
    echo "################ voltage ${volt} mV ################"
    if ! set_voltage "${volt}"; then
        echo "[scan][ERROR] set voltage ${volt} failed, abort"
        restore_init
        exit 1
    fi
    OUT_DIR="${LOG_PATH}/v${volt}"
    warnTotal=0
    runTotal=0
    startSec=$(date +%s)
    while true; do
        elapsed=$(( $(date +%s) - startSec ))
        if [ "${runTotal}" -gt 0 ] && [ "${elapsed}" -ge "${DURATION_SEC}" ]; then
            break # 时间窗耗尽(至少完整跑过一轮), 不再起新轮
        fi
        runTotal=$((runTotal + 1))
        echo ""
        echo "---- [v${volt}] asys diagnose run ${runTotal} (elapsed ${elapsed}s / window ${DURATION_SEC}s) ----"
        run_asys_once "${OUT_DIR}"
        echo "[scan] [v${volt}] run ${runTotal}: Warn count = ${WARN_CNT}"
        warnTotal=$((warnTotal + WARN_CNT))
    done
    realDur=$(( $(date +%s) - startSec ))
    echo "[scan] [v${volt}] window done: ${runTotal} runs, total Warn = ${warnTotal}, real duration ${realDur}s"
    RUN_WARN[$volt]=${warnTotal}
    RUN_RUNS[$volt]=${runTotal}
    RUN_DUR[$volt]=${realDur}
    WARN_ACC[$volt]=$(( ${WARN_ACC[$volt]:-0} + warnTotal ))
    RUNS_ACC[$volt]=$(( ${RUNS_ACC[$volt]:-0} + runTotal ))
    DUR_ACC[$volt]=$(( ${DUR_ACC[$volt]:-0} + realDur ))

    # 抓取 AML Warn 信息并删除 plog 日志
    echo ""
    echo "---- [v${volt}] grep AML from ${AML_LOG_DIR} ----"
    if [ -d "${AML_LOG_DIR}" ]; then
        grep -rn AML "${AML_LOG_DIR}" || echo "(no AML found in ${AML_LOG_DIR})"
        rm -rf "${AML_LOG_DIR}/plog"
        echo "[scan] [v${volt}] ${AML_LOG_DIR}/plog removed"
    else
        echo "[scan][WARN] aml log dir not found: ${AML_LOG_DIR}, skip grep/remove"
    fi
done

    # 当轮小结(每个整体循环结束后输出该轮各档位统计)
    echo ""
    echo "---------- RUN ${run}/${RUN_COUNT} SUMMARY ----------"
    printf "%-10s | %-12s | %-10s | %-12s\n" "voltage" "duration_s" "asys_runs" "warn_count"
    printf "%-10s-+-%-12s-+-%-10s-+-%-12s\n" "----------" "------------" "----------" "------------"
    for volt in "${VOLTS[@]}"; do
        printf "%-10s | %-12s | %-10s | %-12s\n" "${volt}" "${RUN_DUR[$volt]:-0}" "${RUN_RUNS[$volt]:-0}" "${RUN_WARN[$volt]:-0}"
    done
done

# 结束: 恢复正常电压并汇总(跨整体循环累计)
restore_init
echo ""
echo "==================== AIC STL SCAN SUMMARY (${RUN_COUNT} run(s), accumulated) ===================="
printf "%-10s | %-12s | %-10s | %-12s\n" "voltage" "duration_s" "asys_runs" "warn_count"
printf "%-10s-+-%-12s-+-%-10s-+-%-12s\n" "----------" "------------" "----------" "------------"
for volt in "${VOLTS[@]}"; do
    printf "%-10s | %-12s | %-10s | %-12s\n" "${volt}" "${DUR_ACC[$volt]:-0}" "${RUNS_ACC[$volt]:-0}" "${WARN_ACC[$volt]:-0}"
done
echo "------------------------------------------------"
echo "[scan] finished at $(date '+%F %T'), all logs in ${MAIN_LOG}, asys outputs in ${LOG_PATH}/v*/"
