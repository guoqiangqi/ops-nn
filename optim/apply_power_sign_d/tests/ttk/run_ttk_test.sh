#!/bin/bash
# ============================================================================
# ApplyPowerSignD TTK 测试脚本
# ============================================================================
# 使用方法:
#   1. 确保 ops-test-kit 已安装到 /workspace/ops-test-kit
#      git clone https://gitcode.com/cann/ops-test-kit /workspace/ops-test-kit
#   2. 确保算子已编译并部署为 vendor
#   3. 运行: bash run_ttk_test.sh
# ============================================================================

set -e

# ============================================================================
# 配置区域
# ============================================================================

# TTK 根目录
TTK_ROOT="${TTK_ROOT:-/home/n00510161/code/ops-test-kit}"

# CANN 安装路径
CANN="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}"

# 算子 vendor 名称
VENDOR="custom_nn"

# 算子名称
OP_NAME="apply_power_sign_d"

# SoC 版本
SOC="${SOC:-ascend950}"

# 脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================================
# 环境检查
# ============================================================================

echo "=========================================="
echo "ApplyPowerSignD TTK 测试环境检查"
echo "=========================================="

# 检查 TTK 是否存在
if [ ! -d "$TTK_ROOT" ]; then
    echo "❌ TTK 未找到: $TTK_ROOT"
    echo "   请执行: git clone https://gitcode.com/cann/ops-test-kit $TTK_ROOT"
    exit 1
fi
echo "✅ TTK 路径: $TTK_ROOT"

# 检查 CANN 是否存在
if [ ! -d "$CANN" ]; then
    echo "❌ CANN 未找到: $CANN"
    exit 1
fi
echo "✅ CANN 路径: $CANN"

# 检查 NPU 设备
if ! command -v npu-smi &> /dev/null; then
    echo "⚠️  npu-smi 未找到，跳过设备检查"
else
    echo "✅ NPU 设备:"
    npu-smi info | grep -E "NPU [0-9]+:|Status:" | head -4
fi

# ============================================================================
# 环境设置
# ============================================================================

echo ""
echo "=========================================="
echo "设置环境变量"
echo "=========================================="

# 加载 CANN 环境
if [ -f "$CANN/bin/setenv.bash" ]; then
    source "$CANN/bin/setenv.bash"
    echo "✅ 已加载 CANN 环境"
elif [ -f "$CANN/set_env.sh" ]; then
    source "$CANN/set_env.sh"
    echo "✅ 已加载 CANN 环境"
else
    echo "⚠️  未找到 CANN 环境脚本"
fi

# 设置 PYTHONPATH（关键！）
VTBE="$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe"
BTBE="$CANN/opp/built-in/op_impl/ai_core/tbe"
SP="$CANN/python/site-packages"

export PYTHONPATH="$VTBE:$BTBE:$SP:$PYTHONPATH"
echo "✅ PYTHONPATH 已设置"
echo "   - Vendor TBE: $VTBE"
echo "   - Built-in TBE: $BTBE"
echo "   - Site-packages: $SP"

# 启用包内 Golden
export TTK_DISABLE_BUILTIN=0
echo "✅ TTK_DISABLE_BUILTIN=0"

# ============================================================================
# 安装 Golden 函数
# ============================================================================

echo ""
echo "=========================================="
echo "安装 Golden 函数"
echo "=========================================="

GOLDEN_DIR="$TTK_ROOT/ttk/user_defined_modules/op/golden_funcs"
GOLDEN_FILE="$SCRIPT_DIR/golden/apply_power_sign_d.py"

if [ ! -f "$GOLDEN_FILE" ]; then
    echo "❌ Golden 文件未找到: $GOLDEN_FILE"
    exit 1
fi

# 复制 Golden 文件
cp "$GOLDEN_FILE" "$GOLDEN_DIR/"
echo "✅ 已复制 Golden 到: $GOLDEN_DIR/"

# 注册 Golden（检查是否已注册）
INIT_FILE="$GOLDEN_DIR/__init__.py"
if ! grep -q "from . import apply_power_sign_d" "$INIT_FILE" 2>/dev/null; then
    echo "from . import apply_power_sign_d" >> "$INIT_FILE"
    echo "✅ 已注册 Golden 到 __init__.py"
else
    echo "✅ Golden 已注册"
fi

# ============================================================================
# 运行测试
# ============================================================================

echo ""
echo "=========================================="
echo "运行 TTK 测试"
echo "=========================================="

cd "$TTK_ROOT"

CSV_FILE="$SCRIPT_DIR/testcases/apply_power_sign_d.csv"
RESULT_FILE="$SCRIPT_DIR/results/apply_power_sign_d_result.csv"

# 创建结果目录
mkdir -p "$SCRIPT_DIR/results"

if [ ! -f "$CSV_FILE" ]; then
    echo "❌ CSV 文件未找到: $CSV_FILE"
    exit 1
fi

echo "📋 CSV 文件: $CSV_FILE"
echo "📊 结果文件: $RESULT_FILE"
echo ""

# 运行 TTK kernel 测试
python3 -m ttk kernel \
    -i "$CSV_FILE" \
    -o "$RESULT_FILE" \
    --dump-on-fail \
    "$@"

# ============================================================================
# 结果汇总
# ============================================================================

echo ""
echo "=========================================="
echo "测试结果汇总"
echo "=========================================="

if [ -f "$RESULT_FILE" ]; then
    # 统计通过/失败数量
    TOTAL=$(tail -n +2 "$RESULT_FILE" | wc -l)
    PASS=$(tail -n +2 "$RESULT_FILE" | grep -c "PASS" || true)
    FAIL=$((TOTAL - PASS))
    
    echo "总用例数: $TOTAL"
    echo "通过: $PASS"
    echo "失败: $FAIL"
    echo ""
    
    if [ $FAIL -gt 0 ]; then
        echo "❌ 失败用例:"
        tail -n +2 "$RESULT_FILE" | grep -v "PASS" | cut -d',' -f1
        exit 1
    else
        echo "✅ 所有用例通过！"
    fi
else
    echo "⚠️  结果文件未生成"
    exit 1
fi

echo ""
echo "=========================================="
echo "测试完成"
echo "=========================================="
