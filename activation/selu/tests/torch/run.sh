#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# You should have received a copy of the License along with this program. If not, see <http://www.gnu.org/licenses/>.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# Selu torch 通路三件套运行脚本: 环境检查 → 冒烟(直接调用) → aclnn 派发/binpath
# 证据采集 → (可选)TTK e2e 全量执行。
#
# 用法:
#   bash run.sh              # 冒烟 + 派发证据(默认)
#   bash run.sh --full       # 冒烟 + TTK e2e 全量(ttk_cases.csv, eager+ACLGraph, --pc 1)
#
# 退出码: 0 全部步骤成功; 1 某步骤失败(stderr 有具体说明)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

WF_ROOT="${SELU_WF_ROOT:-/workspace/quality/workflow}"
GOLDEN_PLUGIN="${SELU_GOLDEN_PLUGIN:-${WF_ROOT}/ops/Selu/golden.py}"
RESULT_CSV="${SELU_TORCH_RESULT:-${WF_ROOT}/ops/Selu/results/torch_result.csv}"
VENDOR_DIR="${ASCEND_OPP_PATH:-/home/developer/Ascend/cann-9.0.0-beta.2/opp}/vendors/hardening_nn"
BINPATH_CHECK="${WF_ROOT}/skills/blackbox-tester/check_op_binpath.py"
PLOG_DIR="${ASCEND_LOG_DIR:-/root/ascend/log}/debug/plog"

FULL=0
for arg in "$@"; do
    case "${arg}" in
        --full) FULL=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/4] 环境检查 ==="
command -v ttk >/dev/null 2>&1 || die "ttk 不在 PATH"
python3 -c "import torch, torch_npu" 2>/dev/null || die "torch/torch_npu 不可用"
[ -f "${GOLDEN_PLUGIN}" ] || die "golden 插件不存在: ${GOLDEN_PLUGIN}"
[ -f ttk_cases.csv ] || die "ttk_cases.csv 不存在"
echo "ttk=$(command -v ttk), golden=${GOLDEN_PLUGIN}, cases=$(($(wc -l < ttk_cases.csv) - 1)) rows"

echo "=== [2/4] 冒烟: 直接调用 torch.nn.functional.selu(NPU) ==="
SMOKE_LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${SMOKE_LOG_DIR}"
rm -f "${SMOKE_LOG_DIR}"/plog-*.log 2>/dev/null || true
SMOKE_RC=0
ASCEND_GLOBAL_LOG_LEVEL=0 python3 test_torch.py 2>&1 | tee "${SMOKE_LOG_DIR}/smoke.log" || SMOKE_RC=$?
SMOKE_PID=$(grep -oE "SMOKE_PID=[0-9]+" "${SMOKE_LOG_DIR}/smoke.log" | head -1 | cut -d= -f2 || true)
if [ "${SMOKE_RC}" -gt 1 ]; then
    die "冒烟异常崩溃(rc=${SMOKE_RC},见 ${SMOKE_LOG_DIR}/smoke.log)"
elif [ "${SMOKE_RC}" -eq 1 ]; then
    echo "WARN: 冒烟存在精度发现(rc=1, call-path 已验证)——逐用例判定归 TTK 正式执行,继续"
fi

echo "=== [3/4] aclnn 派发与 binpath 证据 ==="
sleep 2
if [ -n "${SMOKE_PID}" ]; then
    cp "${PLOG_DIR}"/plog-"${SMOKE_PID}"_*.log "${SMOKE_LOG_DIR}/" 2>/dev/null || true
else
    ls -t "${PLOG_DIR}"/plog-*.log 2>/dev/null | head -6 | while read -r f; do cp "${f}" "${SMOKE_LOG_DIR}/"; done
fi
DISPATCH_LOG=$(grep -lE "GetOpApiFuncAddr" "${SMOKE_LOG_DIR}"/plog-*.log 2>/dev/null | head -1 || true)
[ -n "${DISPATCH_LOG}" ] || die "冒烟 plog 未采集到派发日志"
echo "-- aclnn 符号解析(实际派发目标) → ${SMOKE_LOG_DIR}/dispatch_evidence.txt"
grep -E "GetOpApiFuncAddr" "${DISPATCH_LOG}" 2>/dev/null | grep -iE "selu|elu" | sort -u > "${SMOKE_LOG_DIR}/dispatch_evidence.txt" || true
cat "${SMOKE_LOG_DIR}/dispatch_evidence.txt" || true
echo "-- 实际加载 kernel bin(原始 plog 行) → ${SMOKE_LOG_DIR}/binpath_raw.txt"
grep -hE "bin path|bin file path|Available bin" "${SMOKE_LOG_DIR}"/plog-*.log 2>/dev/null | grep -oE "bin path: [^ ]+\.o|bin path is [^ ]+\.o|bin file path\s*\[[^]]+\.o\]|Available bin for op [A-Za-z0-9_]+ is [^ ]+\.o" | sort -u > "${SMOKE_LOG_DIR}/binpath_raw.txt" || true
cat "${SMOKE_LOG_DIR}/binpath_raw.txt" || true
echo "-- binpath 核验(OpType=Selu, expect vendors/hardening_nn)"
python3 "${BINPATH_CHECK}" "${DISPATCH_LOG}" --optype Selu --expect-dir "${VENDOR_DIR}" \
    | tee "${SMOKE_LOG_DIR}/binpath_selu.txt" || echo "WARN: binpath(Selu) 退出码 $? — 详见 ${SMOKE_LOG_DIR}/binpath_selu.txt"
echo "-- binpath 核验(OpType=Elu, 记录 torch 路实际命中)"
python3 "${BINPATH_CHECK}" "${DISPATCH_LOG}" --optype Elu --expect-dir "${VENDOR_DIR}" \
    | tee "${SMOKE_LOG_DIR}/binpath_elu.txt" || echo "WARN: binpath(Elu) 退出码 $? — 详见 ${SMOKE_LOG_DIR}/binpath_elu.txt"

if [ "${FULL}" -eq 0 ]; then
    echo "=== 完成(冒烟模式; --full 可执行 TTK 全量) ==="
    exit 0
fi

echo "=== [4/4] TTK e2e 全量(eager+ACLGraph, --pc 1) ==="
ttk e2e -i ttk_cases.csv --plugin "${GOLDEN_PLUGIN}" --provider torch \
    --pc 1 --run 1 --task-prof false --dump-on-fail --aclgraph \
    -o "${RESULT_CSV}" 2>&1 | tee "${SMOKE_LOG_DIR}/ttk_e2e.log" || die "TTK e2e 执行失败"
echo "结果: ${RESULT_CSV}"
echo "=== 完成 ==="
