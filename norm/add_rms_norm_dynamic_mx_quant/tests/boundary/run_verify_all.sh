#!/bin/bash
# 全面验证 AddRmsNormDynamicMxQuant 算子（含 rstd）
# 覆盖：dtype组合、quant_alg、数据模式、边界条件
set -o pipefail

BINARY_DIR="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/examples"
GOLDEN="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/golden_add_rms_norm_dynamic_mx_quant.py"
CANNSIM="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/run_cannsim.sh"

PASS=0
FAIL=0
TOTAL=0
SUMMARY=""

run_test() {
    local name="$1" rows="$2" cols="$3" dst="$4" input="$5" mode="$6" alg="$7" beta="$8" round="$9"
    TOTAL=$((TOTAL + 1))
    echo "================================================================"
    echo "[$TOTAL] $name  (rows=$rows cols=$cols dst=$dst input=$input mode=$mode alg=$alg beta=$beta round=$round)"
    echo "================================================================"

    cd "$BINARY_DIR"
    export TEST_ROWS=$rows TEST_COLS=$cols TEST_DST_TYPE=$dst
    export TEST_INPUT_DTYPE=$input TEST_DATA_MODE=$mode
    export TEST_QUANT_ALG=$alg TEST_BETA=$beta TEST_ROUND_MODE=$round

    # 运行仿真
    bash "$CANNSIM" > /dev/null 2>&1

    # 检查仿真是否完成
    if [ ! -f output_y.bin ]; then
        echo "  FAIL: 仿真未产出 output_y.bin"
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\nFAIL  $name  (仿真失败)"
        echo ""
        return
    fi

    # 运行 golden 对比
    local result
    result=$(python3 "$GOLDEN" --bin-dir . 2>&1)
    local exit_code=$?

    # 提取关键信息
    echo "$result" | grep -E "x_out:|y:|y_scale:|rstd:|OVERALL"
    echo ""

    if echo "$result" | grep -q "OVERALL: PASS"; then
        PASS=$((PASS + 1))
        SUMMARY="${SUMMARY}\nPASS  $name"
    else
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\nFAIL  $name"
    fi
}

echo "=========================================="
echo " AddRmsNormDynamicMxQuant 全面验证"
echo " 含 4 个输出：x, y, mxscale, rstd"
echo "=========================================="
echo ""

# ============================================================
# 组 1: 基础 dtype 组合 (bf16/fp16 → FP8/FP4)
# ============================================================
run_test "bf16_fp8e4m3_normal"    2 128 36 bf16 0 0 0 rint
run_test "bf16_fp8e5m2_normal"    2 128 35 bf16 0 0 0 rint
run_test "bf16_fp4e2m1_normal"    2 128 40 bf16 0 0 0 rint
run_test "fp16_fp8e4m3_normal"    2 128 36 fp16 0 0 0 rint

# ============================================================
# 组 2: quant_alg=1 (ceil exponent, 仅 FP8)
# ============================================================
run_test "alg1_bf16_fp8e4m3"      2 128 36 bf16 0 1 0 rint
run_test "alg1_bf16_fp8e5m2"      2 128 35 bf16 0 1 0 rint
run_test "alg1_fp16_fp8e4m3"      2 128 36 fp16 0 1 0 rint

# ============================================================
# 组 3: 溢出/极端数据
# ============================================================
run_test "large_data_bf16"        2 128 36 bf16 1 0 0 rint
run_test "huge_data_bf16"         2 128 36 bf16 2 0 0 rint

# ============================================================
# 组 4: 边界条件
# ============================================================
run_test "zeros_bf16"             2 128 36 bf16 3 0 0 rint
run_test "spike_bf16"             2 128 36 bf16 7 0 0 rint
run_test "tiny_bf16"              2 128 36 bf16 5 0 0 rint

# ============================================================
# 组 5: 不同 shape
# ============================================================
run_test "shape_4x256_bf16"       4 256 36 bf16 0 0 0 rint
run_test "shape_1x64_bf16"        1  64 36 bf16 0 0 0 rint

# ============================================================
# 组 6: 带 beta
# ============================================================
run_test "beta_bf16_fp8e4m3"      2 128 36 bf16 0 0 1 rint

echo ""
echo "=========================================="
echo " 测试汇总"
echo "=========================================="
echo "总计: $TOTAL   通过: $PASS   失败: $FAIL"
echo ""
echo -e "$SUMMARY"
echo ""
