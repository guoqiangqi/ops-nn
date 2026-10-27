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

# Conv3D 电压调压(DVFS)测试调度脚本(dvfs_run.sh)
#
# 流程:
#   1. 初始电压 ${INIT_VOLT} 下执行一次 Conv3D 用例作为统计基准(baseline);
#   2. 降压阶段: 迭代 ${ITER_COUNT} 次, 第 i 次调压到 INIT_VOLT - i*STEP 后执行用例;
#   3. 降压结束后恢复初始电压;
#   4. 升压阶段: 迭代 ${ITER_COUNT} 次, 第 i 次调压到 INIT_VOLT + i*STEP 后执行用例;
#   5. 结束后恢复初始电压, 汇总输出.
#
# 每次调压执行两个命令(参数一致):
#   cd ${TOOL_DIR} && ./lptest1d0 dvfsaic 0 0 1650 <volt> && ./lptest1d1 dvfsaic 0 0 1650 <volt>
#
# 每次测试后:
#   - run.sh 输出中的 RESULT 段打屏并追加到 ${CASE_DIR}/log.log(带 标签/方向/电压 标注, 用于统计错误频率);
#   - 若生成了 err.log, 重命名备份为 err.{baseline|down.N|up.N}.log;
#   - 某轮测试 FAIL 不中止流程(正是待捕获现象);
#   - 降压阶段调压失败: 恢复初始电压, 跳过剩余降压迭代, 直接转入升压测试;
#   - 升压阶段调压失败: 恢复初始电压并终止;
#   - 脚本中断(EXIT trap)时会尝试恢复初始电压.
#
# 用法(先按下方常量区修改实际路径):
#   bash dvfs_run.sh

set -u

# ==================== 可配置常量(按实际环境修改) ====================
INIT_VOLT=840                    # 初始电压(基准, 结束时恢复)
VOLT_STEP=30                      # 每次调压步长
ITER_COUNT=5                      # 降压/升压各自迭代次数
DEVICE_ID=1                       # run.sh 使用的 device id
CASE_DIR="/path/to/Conv3Dcase"    # Conv3D 用例目录(run.sh / log.log / err.log 所在)
TOOL_DIR="/path/to/tool"          # lptest1d0 / lptest1d1 工具目录
LPTEST_FIXED_ARGS="dvfsaic 0 0 1650"  # lptest1d0/1d1 的固定参数(电压值追加在最后)
# ====================================================================

LOG_FILE="${CASE_DIR}/log.log"
RESTORE_DONE=0

# ------------------------- 中断保护: 退出前恢复初始电压 -------------------------
restore_init()
{
    echo "[dvfs] restore initial voltage ${INIT_VOLT} ..."
    if ! set_voltage "${INIT_VOLT}"; then
        echo "[dvfs][ERROR] restore to ${INIT_VOLT} failed, MANUAL CHECK REQUIRED"
    fi
    RESTORE_DONE=1
}
on_exit()
{
    if [ "${RESTORE_DONE}" -eq 0 ]; then
        echo "[dvfs] EXIT trap triggered, restoring initial voltage ..."
        restore_init
    fi
}
trap on_exit EXIT

# ------------------------- 功能函数 -------------------------
set_voltage()
{
    local volt="$1"
    echo "[dvfs] set voltage to ${volt}: lptest1d0 ${LPTEST_FIXED_ARGS} ${volt} && lptest1d1 ${LPTEST_FIXED_ARGS} ${volt}"
    (cd "${TOOL_DIR}" && ./lptest1d0 ${LPTEST_FIXED_ARGS} "${volt}") || { echo "[dvfs][ERROR] lptest1d0 failed"; return 1; }
    (cd "${TOOL_DIR}" && ./lptest1d1 ${LPTEST_FIXED_ARGS} "${volt}") || { echo "[dvfs][ERROR] lptest1d1 failed"; return 1; }
    return 0
}

run_test()
{
    # $1 = 标签(baseline / down.N / up.N), $2 = 当前电压值
    local label="$1" volt="$2"
    echo ""
    echo "================ [${label}] voltage=${volt}: run Conv3D test ================"
    local out
    out=$(cd "${CASE_DIR}" && bash run.sh -d "${DEVICE_ID}" 2>&1)
    local rc=$?
    if [ "${rc}" -ne 0 ]; then
        echo "[dvfs][WARN] test [${label}] exited with code ${rc}"
    fi
    # 解析 RESULT 段: 打屏并追加到 log.log(带标签与电压, 用于统计错误频率)
    local result_section
    result_section=$(awk '/RESULT/{flag=1} flag' <<< "${out}")
    if [ -z "${result_section}" ]; then
        result_section="(no RESULT section found in run.sh output, exit code ${rc})"
    fi
    echo "${result_section}"
    {
        echo ""
        echo "-------- [${label}] voltage=${volt} --------"
        echo "${result_section}"
    } >> "${LOG_FILE}"
    # err.log 备份(用例 FAIL 时生成): err.log -> err.{label}.log
    if [ -f "${CASE_DIR}/err.log" ]; then
        mv "${CASE_DIR}/err.log" "${CASE_DIR}/err.${label}.log"
        echo "[dvfs] inconsistent elements of [${label}] backed up to err.${label}.log"
    fi
}

# ------------------------- 主流程 -------------------------
echo "[dvfs] start at $(date '+%F %T')"
echo "[dvfs] init_voltage=${INIT_VOLT}, step=${VOLT_STEP}, iter_count=${ITER_COUNT}, device=${DEVICE_ID}"
echo "[dvfs] case_dir=${CASE_DIR}"
echo "[dvfs] tool_dir=${TOOL_DIR}"
echo "[dvfs] log file: ${LOG_FILE}"

# 阶段 1: 初始电压基准测试
run_test "baseline" "${INIT_VOLT}"

# 阶段 2: 降压测试(第 i 次调压到 INIT_VOLT - i*STEP 后执行, 共 ITER_COUNT 轮)
# 调压失败: 恢复初始电压后跳出, 转入升压阶段
DOWN_ABORTED=0
for i in $(seq 1 "${ITER_COUNT}"); do
    volt=$((INIT_VOLT - i * VOLT_STEP))
    if ! set_voltage "${volt}"; then
        echo "[dvfs][ERROR] set voltage ${volt} failed during DOWN phase, restore init voltage and switch to UP phase"
        DOWN_ABORTED=1
        break
    fi
    run_test "down.${i}" "${volt}"
done

# 阶段 3: 恢复初始电压
restore_init

# 阶段 4: 升压测试(第 i 次调压到 INIT_VOLT + i*STEP 后执行, 共 ITER_COUNT 轮)
# 调压失败: 恢复初始电压并终止
for i in $(seq 1 "${ITER_COUNT}"); do
    volt=$((INIT_VOLT + i * VOLT_STEP))
    if ! set_voltage "${volt}"; then
        echo "[dvfs][ERROR] set voltage ${volt} failed during UP phase, abort"
        restore_init
        exit 1
    fi
    run_test "up.${i}" "${volt}"
done

# 阶段 5: 结束, 恢复初始电压并汇总
restore_init
echo ""
echo "==================== DVFS TEST FINISHED ===================="
echo "[dvfs] finished at $(date '+%F %T')"
echo "[dvfs] all RESULT records in ${LOG_FILE}"
echo "[dvfs] err backups in ${CASE_DIR}: $(ls "${CASE_DIR}"/err.*.log 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
