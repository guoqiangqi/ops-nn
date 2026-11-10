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

# Conv3Dv2Quant 电压顺序扫描(DVFS)测试调度脚本(dvfs_run.sh, int8 反量化 conv3dv2, NDHWC 输出)
#
# 流程:
#   1. 按最低电压/步长/档位数计算待测档位(等差数列, 含最低电压):
#      例: MIN_VOLT=780, VOLT_STEP=30, LEVEL_COUNT=5 -> 780 810 840 870 900 共 5 档;
#   2. 每个整体循环(RUN)内从低到高逐档递增调压并执行用例;
#   3. 整体循环次数由 --run 控制(默认 1): 各档位迭代数与失败数跨循环累计;
#   4. 结束后恢复 RESTORE_VOLT, 并输出各档位统计表(每个 RUN 结束亦有当轮小结):
#      各档位的执行轮数/总迭代次数/失败迭代次数
#      (从每轮 RESULT 中解析 "N iterations executed" 与 "failed iters" 列表, 按档位累加;
#       单次测试迭代数由 src/main.cpp 的 kLoopCount 控制).
#
# 说明:
#   - 电压从低到高顺序递增, --run 控制整体循环次数(每个循环完整扫描一遍全部档位);
#   - 每次运行创建独立日志目录 ${CASE_DIR}/dvfs_log_<时间戳>/, 其中存放:
#     dvfs.log(每轮 RESULT 记录与统计表) 与 err.run<N>.v<volt>.log(FAIL 轮的不一致条目备份, 跨 run 唯一);
#   - 某轮测试 FAIL 不中止流程(正是待捕获现象); 调压失败则恢复 RESTORE_VOLT 并跳过该档继续;
#   - 脚本中断(EXIT trap)时会尝试恢复 RESTORE_VOLT;
#   - 依赖目标机 libopapi.so 已包含 NDHWC 输出放开能力(见工程 README 第 2 节);
#   - 目标机无编译器时用预编译模式: PREBUILT=1 bash dvfs_run.sh ...
#     (环境变量自动透传给内部调用的 run.sh, 跳过其编译步骤).
#
# 用法(先按下方常量区修改实际路径):
#   bash dvfs_run.sh [-d <device_id>] [-c <case_id>] [--run <count>]
#     device_id 默认 0(常量区 DEVICE_ID), 可被 -d 命令行选项覆盖;
#     case_id 默认 0(0..5 对应 ttk_kernel_conv3d_int8_dequant.csv 六条用例), 可被 -c 命令行选项覆盖;
#     调压工具按 device_id 命名: lptest<device_id>d0 / lptest<device_id>d1,
#     执行前会检查二者是否存在于 TOOL_DIR, 缺失则报错退出.

set -u

# ==================== 可配置常量(按实际环境修改) ====================
MIN_VOLT=750                     # 最低待测电压(档位起点, 属于档位之一)
VOLT_STEP=30                      # 档位间隔
LEVEL_COUNT=6                     # 档位数(待测电压共 LEVEL_COUNT 档: MIN_VOLT + i*VOLT_STEP)
RUN_COUNT=1                       # 整体循环次数(默认 1, 可被 --run 命令行选项覆盖): 每个循环从低到高完整扫描一遍全部档位
RESTORE_VOLT=840                  # 结束/调压失败/中断时恢复到的正常工作电压
DEVICE_ID=0                       # run.sh 使用的 device id(默认值, 可被 -d 命令行选项覆盖)
CASE_ID=0                         # 用例编号(透传给 run.sh 的 -c 参数, 0..5), 默认 case 0, 可被 -c 命令行选项覆盖
CASE_DIR="/path/to/Conv3Dv2Quantcase"    # Conv3Dv2Quant 用例目录(日志目录 dvfs_log_<时间戳>/ 创建在此)
TOOL_DIR="/path/to/tool"          # lptest1d0 / lptest1d1 工具目录
LPTEST_FIXED_ARGS="dvfsaic 0 0 1650"  # lptest<device_id>d0/1d1 的固定参数(电压值追加在最后)
# ====================================================================

# ------------------------- 参数解析: -c <case_id> 覆盖默认用例 -------------------------
while [ $# -ge 1 ]; do
    case "$1" in
        -d|--device)
            [ $# -ge 2 ] || { echo "[dvfs][ERROR] option $1 requires a value"; exit 1; }
            [[ "$2" =~ ^[0-9]+$ ]] || { echo "[dvfs][ERROR] invalid device id: $2 (expected a non-negative integer)"; exit 1; }
            DEVICE_ID="$2"; shift 2 ;;
        -c|--case)
            [ $# -ge 2 ] || { echo "[dvfs][ERROR] option $1 requires a value"; exit 1; }
            [[ "$2" =~ ^[0-9]+$ ]] || { echo "[dvfs][ERROR] invalid case id: $2 (expected a non-negative integer)"; exit 1; }
            CASE_ID="$2"; shift 2 ;;
        --run)
            [ $# -ge 2 ] || { echo "[dvfs][ERROR] option $1 requires a value"; exit 1; }
            [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "[dvfs][ERROR] invalid run count: $2 (expected a positive integer)"; exit 1; }
            RUN_COUNT="$2"; shift 2 ;;
        -h|--help)
            sed -n '14,38p' "$0"; exit 0 ;;
        *)
            echo "[dvfs][ERROR] unknown argument: $1 (usage: bash dvfs_run.sh [-d <device_id>] [-c <case_id>] [--run <count>])"; exit 1 ;;
    esac
done

# 前置检查: 调压工具按 device_id 命名, 须存在于 TOOL_DIR 且可执行
LPTEST_D0="${TOOL_DIR}/lptest${DEVICE_ID}d0"
LPTEST_D1="${TOOL_DIR}/lptest${DEVICE_ID}d1"
if [ ! -x "${LPTEST_D0}" ] || [ ! -x "${LPTEST_D1}" ]; then
    echo "[dvfs][ERROR] lptest tools for device ${DEVICE_ID} not found in ${TOOL_DIR}:"
    echo "  need: lptest${DEVICE_ID}d0 and lptest${DEVICE_ID}d1"
    echo "  existing: $(ls "${TOOL_DIR}" 2>/dev/null | grep -E "lptest.*d[01]$" | tr "\n" " ")"
    exit 1
fi

LOG_FILE=""  # dvfs.log 路径(主流程创建日志目录后赋值)
RESTORE_DONE=0
SET_FAIL_CNT=0
declare -A ROUNDS_CNT ITER_CNT FAIL_ITER_CNT  # 档位统计: key=电压值, 值=选中轮数/总迭代数/失败迭代数
LAST_ITERS=0  # 最近一轮 run_test 解析出的迭代次数与失败迭代次数(全局传出)
LAST_FAILS=0
# ------------------------- 中断保护: 退出前恢复正常电压 -------------------------
restore_init()
{
    echo "[dvfs] restore voltage to ${RESTORE_VOLT} ..."
    if ! set_voltage "${RESTORE_VOLT}"; then
        echo "[dvfs][ERROR] restore to ${RESTORE_VOLT} failed, MANUAL CHECK REQUIRED"
    fi
    RESTORE_DONE=1
}
on_exit()
{
    if [ "${RESTORE_DONE}" -eq 0 ]; then
        echo "[dvfs] EXIT trap triggered, restoring voltage ..."
        restore_init
    fi
}
trap on_exit EXIT

# ------------------------- 功能函数 -------------------------
set_voltage()
{
    local volt="$1"
    echo "[dvfs] set voltage to ${volt}: lptest${DEVICE_ID}d0 ${LPTEST_FIXED_ARGS} ${volt} && lptest${DEVICE_ID}d1 ${LPTEST_FIXED_ARGS} ${volt}"
    (cd "${TOOL_DIR}" && ./lptest${DEVICE_ID}d0 ${LPTEST_FIXED_ARGS} "${volt}") || { echo "[dvfs][ERROR] lptest${DEVICE_ID}d0 failed"; return 1; }
    (cd "${TOOL_DIR}" && ./lptest${DEVICE_ID}d1 ${LPTEST_FIXED_ARGS} "${volt}") || { echo "[dvfs][ERROR] lptest${DEVICE_ID}d1 failed"; return 1; }
    return 0
}

run_test()
{
    # $1 = 标签(round.N), $2 = 当前电压值; 返回测试退出码
    local label="$1" volt="$2"
    echo ""
    echo "================ [${label}] voltage=${volt}: run Conv3Dv2Quant test (case ${CASE_ID}) ================"
    local out
    local runLogsBefore
    runLogsBefore=$(ls "${CASE_DIR}"/run_*.log 2>/dev/null || true) # 记录测试前已有 run log, 用于识别本轮新产生的
    out=$(cd "${CASE_DIR}" && bash run.sh -d "${DEVICE_ID}" -c "${CASE_ID}" 2>&1)
    local rc=$?
    # 将本轮 run.sh 落盘的完整输出日志移入本次运行日志目录(以标签重命名, 与 err 备份命名对称)
    local newRunLog
    newRunLog=$(comm -13 <(printf '%s\n' "${runLogsBefore}" | sort) <(ls "${CASE_DIR}"/run_*.log 2>/dev/null | sort) | head -1)
    if [ -n "${newRunLog}" ]; then
        mv "${newRunLog}" "${RUN_LOG_DIR}/run.${label}.log"
        echo "[dvfs] full console log of [${label}] moved to ${RUN_LOG_DIR}/run.${label}.log"
    fi
    if [ "${rc}" -ne 0 ]; then
        echo "[dvfs][WARN] test [${label}] exited with code ${rc}"
    fi
    # 解析 RESULT 段: 打屏并追加到 dvfs.log(带标签与电压, 用于统计)
    local result_section
    result_section=$(awk '/RESULT/{flag=1} flag' <<< "${out}")
    if [ -z "${result_section}" ]; then
        result_section="(no RESULT section found in run.sh output, exit code ${rc})"
    fi
    # 从 RESULT 中解析本轮迭代次数与失败迭代次数(单次迭代数由 main.cpp 的 kLoopCount 控制):
    #   PASS 轮: "FINAL: PASS, N iterations executed, N-1 compared with baseline, all consistent"
    #   FAIL 轮: "FINAL: FAIL, N iterations executed, failed iters: a b c" (失败迭代数 = 列表长度)
    LAST_ITERS=0
    LAST_FAILS=0
    local m
    m=$(grep -oE '[0-9]+ iterations executed' <<< "${result_section}" | head -1 | grep -oE '^[0-9]+')
    [ -n "${m}" ] && LAST_ITERS=${m}
    if grep -q 'FINAL: FAIL' <<< "${result_section}"; then
        LAST_FAILS=$(grep -oE 'failed iters: [0-9 ]+' <<< "${result_section}" | grep -oE '[0-9]+' | wc -l)
    fi
    echo "${result_section}"
    {
        echo ""
        echo "-------- [${label}] voltage=${volt} --------"
        echo "${result_section}"
    } >> "${LOG_FILE}"
    # err.log 备份(用例 FAIL 时生成, NDHWC 坐标): err.log -> ${RUN_LOG_DIR}/err.{label}.log
    if [ -f "${CASE_DIR}/err.log" ]; then
        mv "${CASE_DIR}/err.log" "${RUN_LOG_DIR}/err.${label}.log"
        echo "[dvfs] inconsistent elements of [${label}] backed up to ${RUN_LOG_DIR}/err.${label}.log"
    fi
    return "${rc}"
}

# ------------------------- 主流程 -------------------------
# 计算待测档位集合: MIN_VOLT + i*VOLT_STEP, i = 0..LEVEL_COUNT-1
VOLTS=()
for i in $(seq 0 $((LEVEL_COUNT - 1))); do
    VOLTS+=($((MIN_VOLT + i * VOLT_STEP)))
done
# 本次运行日志目录(每次独立, 存放 dvfs.log 与 err.round.N.log 备份)
RUN_LOG_DIR="${CASE_DIR}/dvfs_log_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RUN_LOG_DIR}"
LOG_FILE="${RUN_LOG_DIR}/dvfs.log"
echo "[dvfs] start at $(date '+%F %T')"
echo "[dvfs] case_id=${CASE_ID}, device=${DEVICE_ID}"
echo "[dvfs] min_voltage=${MIN_VOLT}, step=${VOLT_STEP}, level_count=${LEVEL_COUNT}, run_count=${RUN_COUNT}"
echo "[dvfs] candidate voltages: ${VOLTS[*]}"
echo "[dvfs] restore voltage: ${RESTORE_VOLT}"
echo "[dvfs] case_dir=${CASE_DIR}"
echo "[dvfs] tool_dir=${TOOL_DIR}"
echo "[dvfs] log dir: ${RUN_LOG_DIR}"

# 顺序递增扫描: 外层整体循环(--run), 内层从低到高逐档
for run in $(seq 1 "${RUN_COUNT}"); do
    echo ""
    echo "======================== RUN ${run}/${RUN_COUNT} (voltages low -> high) ========================"
    declare -A ITER_R FAIL_R  # 当轮各档位迭代/失败统计(key=电压值, 每轮重置)
    for volt in "${VOLTS[@]}"; do
        if ! set_voltage "${volt}"; then
            echo "[dvfs][ERROR] set voltage ${volt} failed, restore and skip"
            SET_FAIL_CNT=$((SET_FAIL_CNT + 1))
            {
                echo ""
                echo "-------- [run${run}.v${volt}] set voltage FAILED, skipped --------"
            } >> "${LOG_FILE}"
            restore_init
            continue
        fi
        run_test "run${run}.v${volt}" "${volt}"
        rc=$?
        # 按档位累加: 执行轮数 / 总迭代次数 / 失败迭代次数(当轮与跨轮累计)
        ROUNDS_CNT[$volt]=$(( ${ROUNDS_CNT[$volt]:-0} + 1 ))
        ITER_CNT[$volt]=$(( ${ITER_CNT[$volt]:-0} + LAST_ITERS ))
        FAIL_ITER_CNT[$volt]=$(( ${FAIL_ITER_CNT[$volt]:-0} + LAST_FAILS ))
        ITER_R[$volt]=${LAST_ITERS}
        FAIL_R[$volt]=${LAST_FAILS}
    done
    # 当轮小结
    echo ""
    echo "---------- RUN ${run}/${RUN_COUNT} SUMMARY ----------"
    printf "%-8s | %-11s | %-14s\n" "voltage" "iterations" "failed_iters"
    printf "%-8s-+-%-11s-+-%-14s\n" "--------" "-----------" "--------------"
    for volt in "${VOLTS[@]}"; do
        printf "%-8s | %-11s | %-14s\n" "${volt}" "${ITER_R[$volt]:-0}" "${FAIL_R[$volt]:-0}"
    done
done

# 结束: 恢复正常电压并汇总(统计表同时打屏并追加到 dvfs.log)
restore_init
{
    echo ""
    echo "==================== DVFS SCAN SUMMARY (${RUN_COUNT} run(s), accumulated) ===================="
    printf "%-8s | %-7s | %-11s | %-14s\n" "voltage" "rounds" "iterations" "failed_iters"
    printf "%-8s-+-%-7s-+-%-11s-+-%-14s\n" "--------" "-------" "-----------" "--------------"
    total_rounds=0
    total_iters=0
    total_fails=0
    for v in $(printf '%s\n' "${!ITER_CNT[@]}" | sort -n); do
        printf "%-8s | %-7s | %-11s | %-14s\n" "${v}" "${ROUNDS_CNT[$v]}" "${ITER_CNT[$v]}" "${FAIL_ITER_CNT[$v]:-0}"
        total_rounds=$((total_rounds + ROUNDS_CNT[$v]))
        total_iters=$((total_iters + ITER_CNT[$v]))
        total_fails=$((total_fails + ${FAIL_ITER_CNT[$v]:-0}))
    done
    echo "------------------------------------------------"
    echo "runs: ${RUN_COUNT}, executed rounds: ${total_rounds}, total iterations: ${total_iters}, failed iterations: ${total_fails}, set-voltage skipped: ${SET_FAIL_CNT}"
    echo "[dvfs] err backups in ${RUN_LOG_DIR}"
    echo "[dvfs] finished at $(date '+%F %T'), all RESULT records in ${LOG_FILE}"
} | tee -a "${LOG_FILE}"
