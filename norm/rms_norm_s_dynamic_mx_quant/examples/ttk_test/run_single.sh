#!/bin/bash
# 单用例执行 (逐条跑，避免批跑环境挂)
# Usage: bash run_single.sh <index>  # index 从 0 开始
IDX=${1:?usage: run_single.sh <index>}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CSV="$SCRIPT_DIR/rms_norm_s_dynamic_mx_quant.csv"
LOG_DIR="$SCRIPT_DIR/logs_single"
mkdir -p "$LOG_DIR"

# 取用例名作为日志文件名
CASE_NAME=$(awk -F, -v i=$((IDX+2)) 'NR==i {print $1}' "$CSV")
LOG_FILE="$LOG_DIR/case_${IDX}_${CASE_NAME}.log"

WORKSPACE=/mnt/workspace/w00947675
CANN_HOME=$WORKSPACE/Ascend/cann-9.0.0
TTK_DIR=$WORKSPACE/opstest/ttk
VENDOR_NAME=custom_nn

cd "$TTK_DIR"
source $CANN_HOME/set_env.sh 2>/dev/null
source $CANN_HOME/vendors/$VENDOR_NAME/bin/set_env.bash 2>/dev/null
export ASCEND_ROOT=$CANN_HOME
export ASCEND_OPP_KERNEL_PATH=$ASCEND_ROOT

echo "[run_single] idx=$IDX case=$CASE_NAME log=$LOG_FILE"
bash run.sh "$CSV" -c=false -d=false -b=release -s=false --warmup=false --1982model --ti=$IDX 2>&1 | tee "$LOG_FILE"
