#!/bin/bash
# Torch 通路验证执行脚本 - ApplyPowerSignD

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Torch 通路验证 - ApplyPowerSignD"
echo "========================================"
echo ""

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH，使用默认路径"
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}

VENDOR_LIB_DIR="${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib"
if [ -d "$VENDOR_LIB_DIR" ]; then
    export LD_LIBRARY_PATH=${VENDOR_LIB_DIR}:${LD_LIBRARY_PATH}
fi

# 设置日志等级为 DEBUG
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1

echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
echo "ASCEND_GLOBAL_LOG_LEVEL: ${ASCEND_GLOBAL_LOG_LEVEL} (DEBUG)"
echo ""

detect_python_bin() {
    if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
        echo "$PYTHON_BIN"; return 0
    fi
    for cand in \
        "$HOME/torch-venv/bin/python" \
        "$HOME/torch-venv/bin/python3" \
        "$HOME/.venv/cann/bin/python" \
        "$HOME/pytorch_env/bin/python"; do
        if [ -x "$cand" ] && "$cand" -c "import torch_npu" >/dev/null 2>&1; then
            echo "$cand"; return 0
        fi
    done
    command -v python3 >/dev/null 2>&1 && echo "python3"
}
PY_BIN=$(detect_python_bin)
if [ -z "$PY_BIN" ]; then
    echo "错误: 未找到可用的 python3 解释器"
    exit 1
fi
echo "Python 解释器: $PY_BIN"

echo "检查 Python 依赖..."
if ! "$PY_BIN" -c "import torch" 2>/dev/null; then
    echo "错误: torch 未安装于 $PY_BIN"
    exit 1
fi
if ! "$PY_BIN" -c "import torch_npu" 2>/dev/null; then
    echo "错误: torch_npu 未安装于 $PY_BIN"
    exit 1
fi
echo "依赖检查通过"
echo ""

echo "========================================"
echo "执行 Torch 通路测试"
echo "========================================"
echo ""

cd "${SCRIPT_DIR}"
"$PY_BIN" test_torch_apply_power_sign_d.py
RESULT=$?

echo ""
echo "========================================"
if [ $RESULT -eq 0 ]; then
    echo "Torch 通路: PASS"
else
    echo "Torch 通路: FAIL"
fi
echo "========================================"

exit $RESULT
