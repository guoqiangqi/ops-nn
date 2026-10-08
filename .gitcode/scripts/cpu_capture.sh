#!/usr/bin/env bash

# ==============================================================================
# CPU 异常自动捕获与诊断脚本
# 功能：当 CPU 利用率超过阈值时，自动抓取进程快照、上下文切换指标及函数热点
# ==============================================================================

# 配置项
THRESHOLD=85             # CPU 总使用率触发阈值 (%)
INTERVAL=2               # 轮询检查间隔 (秒)
LOG_DIR="./cpu_snapshots"  # 诊断日志保存目录
PERF_ENABLE=1            # 是否捕获 perf 热点函数 (1:开启, 0:关闭；开启需要 sudo 权限)
PERF_DURATION=3          # perf 采样持续秒数
COOL_DOWN=5              # 触发一次捕获后的冷却等待时间 (秒)，防止频繁刷写磁盘
CPU_CAP=16              # 构建实际占用的逻辑 CPU 核数上限 (0:不限制)

# 退出时打印捕获的快照日志
on_exit() {
    echo ""
    echo "=================================================="
    echo "监控已停止，快照日志内容："
    echo "=================================================="
    if ls "${LOG_DIR}"/cpu_high_*.log >/dev/null 2>&1; then
        for f in "${LOG_DIR}"/cpu_high_*.log; do
            echo "===== ${f} ====="
            cat "${f}"
            echo ""
        done
    else
        echo "（未触发 ${THRESHOLD}% 阈值，无快照日志）"
    fi
}
trap on_exit EXIT

mkdir -p "${LOG_DIR}"

# 机器 CPU 规格过大时给出限制告警，避免构建打满整台机器
# 同时计算统计范围: 有限制时只统计受限核集合，否则统计全部核
if [ "${CPU_CAP}" -gt 0 ]; then
    CPU_RANGE="0-$((CPU_CAP-1))"
    NPROC=$(nproc 2>/dev/null || echo 1)
    if [ "${NPROC}" -gt "${CPU_CAP}" ]; then
        echo "⚠️  警告: 机器逻辑核数 ${NPROC} 超过上限 ${CPU_CAP}"
        echo "  建议使用 taskset 限制构建核数: taskset -c ${CPU_RANGE}"
        echo "  或降低 JOB_NUM / MAKEFLAGS 以匹配受限核数"
    fi
else
    CPU_RANGE="ALL"
fi

echo "=================================================="
echo "CPU 自动捕获监控已启动..."
echo "触发阈值: ${THRESHOLD}% | 检查间隔: ${INTERVAL}s | 日志输出: ${LOG_DIR}"
echo "CPU 核数上限: ${CPU_CAP} (0 表示不限制) | 本机核数: ${NPROC:-$(nproc)} | 统计范围: CPU ${CPU_RANGE}"
echo "按 Ctrl+C 可随时停止运行"
echo "=================================================="

# 获取 CPU 空闲率 (Idle %) 的兼容函数
get_cpu_idle() {
    # 优先使用 mpstat，按受限核集合统计平均空闲率 (与构建使用的核一致)
    if command -v mpstat &> /dev/null; then
        mpstat -P "${CPU_RANGE}" 1 1 | awk 'END{print $NF}'
        return
    fi
    # 兜底使用 top (无法按核集合统计，使用全系统平均)
    top -bn1 | grep -E "(Cpu\(s\)|%Cpu)" | awk -F',' '{for(i=1;i<=NF;i++) if($i ~ /id/) print $i}' | awk '{print $1}'
}

while true; do
    IDLE_VAL=$(get_cpu_idle)

    # 校验是否成功抓到数字
    if [[ -n "$IDLE_VAL" && "$IDLE_VAL" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        # 计算当前 CPU 使用率
        CPU_USAGE=$(awk "BEGIN {printf \"%d\", 100 - ${IDLE_VAL}}")

        if [ "${CPU_USAGE}" -ge "${THRESHOLD}" ]; then
            TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
            SNAPSHOT_FILE="${LOG_DIR}/cpu_high_${TIMESTAMP}_usage${CPU_USAGE}pct.log"
            
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] ⚠️  警告: CPU 使用率飙升至 ${CPU_USAGE}%，正在捕获诊断信息..."

            {
                echo "=================================================="
                echo "时间: $(date +"%Y-%m-%d %H:%M:%S")"
                echo "CPU 总使用率: ${CPU_USAGE}% (阈值: ${THRESHOLD}%)"
                echo "=================================================="
                echo ""

                echo "--- 1. 整体系统状态 (Load Average / CPU 分布) ---"
                top -bn1 | head -n 5
                echo ""

                echo "--- 2. CPU 使用率最高的 15 个进程 ---"
                ps -eo pid,user,%cpu,%mem,stat,comm,args --sort=-%cpu | head -n 16
                echo ""

                echo "--- 3. 系统上下文切换与中断 (vmstat 1 3) ---"
                vmstat 1 3
                echo ""

                echo "--- 4. 上下文切换最多的进程 Top 10 (pidstat) ---"
                if command -v pidstat &> /dev/null; then
                    pidstat -w 1 1 | sort -k 4 -n -r | head -n 12
                else
                    echo "[提示] 未检测到 pidstat 工具 (可通过 sudo apt install sysstat / yum install sysstat 安装)"
                fi
                echo ""

            } > "${SNAPSHOT_FILE}"

            # 5. 可选：捕获 CPU 函数级 Profiling (perf)
            if [ "${PERF_ENABLE}" -eq 1 ]; then
                if command -v perf &> /dev/null; then
                    PERF_FILE="${LOG_DIR}/perf_${TIMESTAMP}.txt"
                    echo "正在执行 ${PERF_DURATION}s 的 perf 热点采样..."
                    sudo perf top -b --duration "${PERF_DURATION}" > "${PERF_FILE}" 2>&1 || true
                    echo "Perf 采样已完成 -> ${PERF_FILE}"
                else
                    echo "[提示] 未检测到 perf 工具，跳过函数级采样"
                fi
            fi

            echo "快照已成功保存至: ${SNAPSHOT_FILE}"
            echo "进入 ${COOL_DOWN}s 冷却期..."
            sleep "${COOL_DOWN}"
        fi
    fi

    sleep "${INTERVAL}"
done
