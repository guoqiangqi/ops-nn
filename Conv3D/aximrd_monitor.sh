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

# device 任务监控采样脚本(aximrd_monitor.sh)
#
# 功能: 监控带标签(TASK_TAG)的任务进程, 一旦检测到任务启动(如 run.sh 任务), 立即开始循环执行
#       aximrd 采样命令(电压/功耗波动), 采样结果输出到 ${LOG_FILE}, 直到任务进程结束;
#       每轮采样带毫秒级时间戳, 便于与测试任务时间对齐.
#
# 每轮采样命令(与既定流程一致, && 串联):
#   cd ${TOOL_DIR} && echo "device${DEVICE_ID} die0" && ./lptest1d0 aximrd 2 3
#                  && echo "device${DEVICE_ID} die1" && ./lptest1d1 aximrd 2 3
#
# 用法:
#   1. 启动本脚本(进入等待状态):
#        bash aximrd_monitor.sh
#   2. 用 exec -a 给任务进程打上 TASK_TAG 标签后拉起任务(标签即 ps 中可见的进程名):
#        bash -c 'exec -a dvfs_task_tag1 bash /path/to/run.sh -d 1'
#      该标签进程存活期 = run.sh 任务的存活期, 任务结束标签进程即消失;
#   3. 脚本自动: 等待标签进程出现 -> 循环采样 -> 标签进程结束自动停止.
#   注意: TASK_TAG 请取唯一名称, 避免与其他进程命令行巧合匹配.
#
# 采样密度说明:
#   - 相邻采样轮之间默认无间隔(SAMPLE_INTERVAL=0), 密度取决于采样命令本身的耗时;
#   - 任务退出检测为 pgrep(毫秒级开销), CHECK_EVERY>1 时每 N 轮采样才检测一次,
#     可进一步降低开销(任务结束后最多多采 N-1 轮, 日志有时间戳可区分).

set -u

# ==================== 可配置常量(按实际环境修改) ====================
TASK_TAG="dvfs_task_tag1"        # 被监控任务的进程名标签(启动任务时 exec -a 指定, 取唯一名称)
DEVICE_ID=1                      # 采样输出文本中的 device id
TOOL_DIR="/path/to/tool"         # lptest1d0 / lptest1d1 工具目录
LOG_FILE="aximrd.log"            # 采样输出文件(相对脚本运行目录)
CHECK_EVERY=1                    # 每采样 N 轮检测一次任务是否结束(1=每轮都查)
SAMPLE_INTERVAL=0                # 相邻两轮采样间隔秒数(0=尽可能密)
POLL_INTERVAL=0.5                # 等待任务出现时的轮询间隔(秒)
# ====================================================================

# 检测带标签的任务进程是否存活
# 说明: exec -a 会将任务进程的 argv[0] 替换为 TASK_TAG, 其 cmdline 以 TAG 开头;
#       用 "^${TASK_TAG} " 锚定开头匹配, 避免误匹配命令行文本中恰好含有该字符串的其他进程(如启动脚本/终端)
has_process()
{
    pgrep -f "^${TASK_TAG} " > /dev/null
}

echo "[monitor] waiting for task tagged '${TASK_TAG}' ..."
while ! has_process; do
    sleep "${POLL_INTERVAL}"
done
echo "[monitor] $(date '+%F %T') task '${TASK_TAG}' detected, start sampling -> ${LOG_FILE}"

round=0
while true; do
    {
        echo "[$(date '+%F %T.%3N')] device${DEVICE_ID} die0"
        (cd "${TOOL_DIR}" && ./lptest1d0 aximrd 2 3) && \
        echo "device${DEVICE_ID} die1" && \
        (cd "${TOOL_DIR}" && ./lptest1d1 aximrd 2 3)
    } >> "${LOG_FILE}" 2>&1
    round=$((round + 1))
    # 每 CHECK_EVERY 轮检测一次任务是否结束
    if [ $((round % CHECK_EVERY)) -eq 0 ]; then
        if ! has_process; then
            break
        fi
    fi
    # 可选采样间隔(默认 0 = 连续采样)
    if [ "${SAMPLE_INTERVAL}" -gt 0 ]; then
        sleep "${SAMPLE_INTERVAL}"
    fi
done

echo "[monitor] $(date '+%F %T') task '${TASK_TAG}' ended, sampling stopped, total rounds: ${round}"
