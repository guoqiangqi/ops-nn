#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#
# FlashKDA grad — TTK acceptance run (NPU host, L2 standard).
#
#   ./run_ttk.sh                 # 默认 l2：cross_check L2（自动拉起 xpu-server）
#   ./run_ttk.sh validate        # ① 只用 CSV 校验签名/字段（不需设备）
#   ./run_ttk.sh list            # ② 列出用例
#   ./run_ttk.sh l2              # ③ L2 验收：cross_check（需三方 peer）
#   ./run_ttk.sh l2 -t bnsd_s130 # 追加任意 ttk 参数
#
# 环境变量（都有默认值，一般无需设置）：
#   TTK_REPO    ops-test-kit 检出路径  默认 /root/ttk-tool，其次 CODE 下的检出
#   TTK_PY      python 解释器          默认 /opt/conda/envs/wk_py312/bin/python3
#   TTK_CONFIG  cross_check worker 配置（默认本目录 ttk.conf.yaml）
#   KDA_CASES   用例文件（默认本目录 cases/cases_bnsd.csv）
#   KDA_DEVICES 设备号                 默认 1（device 0 目前 TsdOpen 失败）
#   KDA_SEED    输入随机种子           默认 20261027（固定后同一 CSV 可复现）
#   KDA_OUT     结果 CSV               默认 $TTK_REPO/findbug.csv
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 仓库里的 ttk 目录是未跟踪文件，可能被清理：从常驻副本自愈
if [ ! -d "$HERE/flash_kda_grad_ttk" ] && [ -d /root/kda_grad_bench/test/flash_kda_grad/ttk/flash_kda_grad_ttk ]; then
    echo "[self-heal] $HERE 缺少 flash_kda_grad_ttk，从 /root/kda_grad_bench 复制"
    cp -a /root/kda_grad_bench/test/flash_kda_grad/ttk/. "$HERE/" 2>/dev/null || true
fi

if [ -z "${TTK_REPO:-}" ]; then
    for candidate in /root/ttk-tool /home/c00947324/CODE/ops-test-kit; do
        if [ -d "$candidate/ttk" ]; then TTK_REPO="$candidate"; break; fi
    done
fi
TTK_REPO="${TTK_REPO:?set TTK_REPO=/path/to/ops-test-kit (a directory containing ttk/)}"
CASES="${KDA_CASES:-$HERE/cases/cases_bnsd.csv}"
CONFIG="${TTK_CONFIG:-$HERE/ttk.conf.yaml}"
OUT="${KDA_OUT:-$TTK_REPO/findbug.csv}"
DEVICES="${KDA_DEVICES:-1}"
SEED="${KDA_SEED:-20261027}"

# torch/torch_npu 只在 conda 环境里；不 source CANN 会导致 torch_npu 导入失败，
# 也会让 xpu-server 子进程报 libhccl.so not found。
export PATH="/opt/conda/envs/wk_py312/bin:$PATH"
PY="${TTK_PY:-/opt/conda/envs/wk_py312/bin/python3}"
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann/set_env.sh
set -u

# The operator package must be importable by the TTK worker and by the XPU
# server (the third_party entry lives in the same package).
export PYTHONPATH="$HERE:${PYTHONPATH:-}"

cd "$TTK_REPO"

MODE="${1:-l2}"
if [ $# -gt 0 ]; then shift; fi

start_xpu_server() {
    if (exec 3<>/dev/tcp/127.0.0.1/9090) 2>/dev/null; then
        return
    fi
    echo "[xpu] 启动 xpu-server 127.0.0.1:9090（PYTHONPATH=$HERE）"
    setsid nohup "$PY" -m ttk.remote.server.xpu_server --port 9090 \
        > /tmp/xpu_9090.log 2>&1 < /dev/null &
    sleep 8
    rm -f "$TTK_REPO/.ttk/xpu_breaker.json" 2>/dev/null || true
}

run_ttk() {
    "$PY" -m ttk e2e -i "$CASES" --plugin "$HERE/flash_kda_grad_ttk/spec.py" \
        --config "$CONFIG" --devices "$DEVICES" --pc 1 --proc-no-reuse \
        --proc-timeout 3000 --warmup=false --run 1 --seed "$SEED" \
        -o "$OUT" "$@"
}

case "$MODE" in
  validate)
    echo "== ① CSV/签名校验（无需设备）"
    "$PY" -m ttk e2e -i "$CASES" --validate
    ;;
  list)
    echo "== ② 用例列表"
    "$PY" -m ttk list -i "$CASES"
    ;;
  l2)
    echo "== ③ L2 验收：cross_check (mare x2.0 / mere x1.2 / rmse x1.2)"
    start_xpu_server
    run_ttk "$@"
    ;;
  *)
    echo "unknown mode: $MODE (expected: validate|list|l2)" >&2
    exit 2
    ;;
esac
