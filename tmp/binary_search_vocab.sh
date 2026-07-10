#!/bin/bash
# 二分查找 310P 能处理的最大 vocabSize（batch 固定）
# 用法: ./binary_search_vocab.sh <example_binary> [lo] [hi] [timeout_sec]
#   example_binary: 编译出的 test_aclnn_apply_top_k_top_p 可执行文件路径
#   lo/hi: vocab 搜索区间（默认 1024 ~ 2^31+1）
#   timeout: 单次超时秒数（默认 120），超时算 FAIL
# 环境变量: BATCH（默认1）、MODE（默认0）
# 判定: timeout T example V BATCH MODE 退出码 0 = OK(向上二分), 非0(OOM/报错)或超时 = FAIL(向下二分)
set -uo pipefail

EXE="${1:?用法: $0 <example_binary> [lo] [hi] [timeout]}"
LO="${2:-1024}"
HI="${3:-2147483649}"
T="${4:-120}"
BATCH="${BATCH:-1}"
MODE="${MODE:-0}"
LOGDIR="${LOGDIR:-/tmp}"

echo "binary search vocab: exe=$EXE lo=$LO hi=$HI timeout=${T}s batch=$BATCH mode=$MODE"

# 先校验端点：lo 应 OK，hi 应 FAIL，否则提示
echo "--- sanity: lo=$LO ---"
if timeout "$T" "$EXE" "$LO" "$BATCH" "$MODE" > "$LOGDIR/bs_vocab_lo.log" 2>&1; then
  echo "lo=$LO OK"
else
  echo "lo=$LO FAIL —— 下界太高，请调小 lo"; exit 1
fi
echo "--- sanity: hi=$HI ---"
if timeout "$T" "$EXE" "$HI" "$BATCH" "$MODE" > "$LOGDIR/bs_vocab_hi.log" 2>&1; then
  echo "hi=$HI OK —— 上界太低，请调大 hi"; exit 1
else
  echo "hi=$HI FAIL"
fi

while [ $((HI - LO)) -gt 1024 ]; do
  MID=$(( (LO + HI) / 2 ))
  printf '=== vocab=%s (lo=%s hi=%s) ... ' "$MID" "$LO" "$HI"
  if timeout "$T" "$EXE" "$MID" "$BATCH" "$MODE" > "$LOGDIR/bs_vocab_${MID}.log" 2>&1; then
    echo "OK"; LO=$MID
  else
    echo "FAIL"; HI=$MID
  fi
done

echo "===== RESULT ====="
echo "max OK vocab   = $LO"
echo "min FAIL vocab = $HI"
echo "详细日志: $LOGDIR/bs_vocab_*.log"
