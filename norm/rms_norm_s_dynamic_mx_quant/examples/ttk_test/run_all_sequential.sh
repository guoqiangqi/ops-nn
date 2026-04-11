#!/bin/bash
# 顺序逐条跑（每条都是独立的 TTK 调用，不是批跑）
START=${1:-0}
END=${2:-16}
DIR="$(cd "$(dirname "$0")" && pwd)"
SUMMARY="$DIR/logs_single/summary.txt"
: > "$SUMMARY"
for i in $(seq $START $END); do
    echo "=========== case $i start $(date +%T) ===========" | tee -a "$SUMMARY"
    bash "$DIR/run_single.sh" $i
    rc=$?
    LOG=$(ls "$DIR/logs_single/case_${i}_"*.log 2>/dev/null | tail -1)
    RESULT=$(grep -E "STATUS:.*PRECISION_STATUS" "$LOG" 2>/dev/null | tail -1)
    BIN=$(grep -E "BIN_GOLD|BIN_MEM" "$LOG" 2>/dev/null | tail -1)
    echo "case $i rc=$rc | $RESULT | $BIN" | tee -a "$SUMMARY"
done
echo "=========== all done $(date +%T) ===========" | tee -a "$SUMMARY"
