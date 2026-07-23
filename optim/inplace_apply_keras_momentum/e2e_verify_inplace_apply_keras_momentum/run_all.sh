#!/bin/bash
# 自定义算子端到端双通路验证 - 一键执行脚本
# 算子: InplaceApplyKerasMomentum (ACLNNTYPE=aclnn_exclude, 仅 GE IR)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

TIMESTAMP="$(date +'%Y%m%d_%H%M%S')"
SUMMARY_LOG="${LOG_DIR}/verify_summary_${TIMESTAMP}.log"
SUMMARY_LATEST="${LOG_DIR}/verify_summary.log"

GEIR_PASS=false
TORCH_PASS=false
TORCH_SKIPPED=false

# 同步输出到屏幕和汇总日志
exec > >(tee "${SUMMARY_LOG}") 2>&1

echo "========================================================"
echo "自定义算子端到端双通路验证 - InplaceApplyKerasMomentum"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "torch_api: N/A (aclnn_exclude, 无原生单算子 API)"
echo "========================================================"
echo ""

# ============================================================================
# GE IR 通路
# ============================================================================
echo ">>> [1/2] GE IR 通路验证 <<<"
echo ""

GEIR_LOG="${LOG_DIR}/geir_output_${TIMESTAMP}.log"
if bash "${SCRIPT_DIR}/geir/run.sh" > >(tee "${GEIR_LOG}") 2>&1; then
    GEIR_PASS=true
    echo ""
    echo "[GE IR] PASS - 完整日志: ${GEIR_LOG}"
    cp "${GEIR_LOG}" "${LOG_DIR}/geir_pass.log"
else
    echo ""
    echo "[GE IR] FAIL - 错误日志已保存到: ${GEIR_LOG}"
    cp "${GEIR_LOG}" "${LOG_DIR}/geir_error.log"
fi

echo ""
echo "--------------------------------------------------------"
echo ""

# ============================================================================
# Torch 通路 (跳过)
# ============================================================================
echo ">>> [2/2] Torch 通路验证 <<<"
echo ""

TORCH_LOG="${LOG_DIR}/torch_output_${TIMESTAMP}.log"
if bash "${SCRIPT_DIR}/torch/run.sh" > >(tee "${TORCH_LOG}") 2>&1; then
    TORCH_SKIPPED=true
    cp "${TORCH_LOG}" "${LOG_DIR}/torch_skip.log"
    echo ""
    echo "[Torch] SKIP - 跳过日志: ${TORCH_LOG}"
else
    echo ""
    echo "[Torch] FAIL - 错误日志已保存到: ${TORCH_LOG}"
    cp "${TORCH_LOG}" "${LOG_DIR}/torch_error.log"
fi

echo ""

# ============================================================================
# 汇总
# ============================================================================
echo "========================================================"
echo "验证结果汇总"
echo "========================================================"
echo ""

if [ "$GEIR_PASS" = true ]; then
    echo "  GE IR 通路:  PASS  (日志: logs/geir_pass.log)"
else
    echo "  GE IR 通路:  FAIL  (日志: logs/geir_error.log)"
fi

if [ "$TORCH_SKIPPED" = true ]; then
    echo "  Torch 通路:  SKIP  (原因: aclnn_exclude, 无原生单算子 API; 日志: logs/torch_skip.log)"
elif [ "$TORCH_PASS" = true ]; then
    echo "  Torch 通路:  PASS  (日志: logs/torch_pass.log)"
else
    echo "  Torch 通路:  FAIL  (日志: logs/torch_error.log)"
fi

echo ""
echo "========================================================"

# 留一个 latest 软链方便查看最近一次结果
ln -sf "$(basename "${SUMMARY_LOG}")" "${SUMMARY_LATEST}"

if [ "$GEIR_PASS" = true ] && { [ "$TORCH_PASS" = true ] || [ "$TORCH_SKIPPED" = true ]; }; then
    echo "结论: GE IR 通路验证通过，Torch 通路跳过 (汇总日志: logs/verify_summary.log)"
    echo "========================================================"
    exit 0
else
    echo "结论: 存在验证失败的通路，请查看日志排查 (汇总日志: logs/verify_summary.log)"
    echo "========================================================"
    exit 1
fi
