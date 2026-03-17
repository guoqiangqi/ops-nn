#!/bin/bash
BINARY_DIR="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/examples"
GOLDEN="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/golden_add_rms_norm_dynamic_mx_quant.py"
CANNSIM="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/run_cannsim.sh"

run_test() {
    local name="$1" rows="$2" cols="$3" dst="$4" input="$5" mode="$6" alg="$7" beta="$8" round="$9"
    echo "====== $name ======"
    cd "$BINARY_DIR"
    export TEST_ROWS=$rows TEST_COLS=$cols TEST_DST_TYPE=$dst
    export TEST_INPUT_DTYPE=$input TEST_DATA_MODE=$mode
    export TEST_QUANT_ALG=$alg TEST_BETA=$beta TEST_ROUND_MODE=$round
    bash "$CANNSIM" > /dev/null 2>&1
    python3 "$GOLDEN" --bin-dir . 2>&1 | grep -E "OVERALL|y_scale:|y:.*cos_sim|x_out:|rstd:"
    echo ""
}

# Test 1: Large data (overflow test)
run_test "large_data_bf16_fp8e4m3" 2 128 36 bf16 1 0 0 rint

# Test 2: Huge data (overflow test)
run_test "huge_data_bf16_fp8e4m3" 2 128 36 bf16 2 0 0 rint

# Test 3: quant_alg=1 (previously failing y_scale)
run_test "alg1_bf16_fp8e4m3" 2 128 36 bf16 0 1 0 rint

# Test 4: quant_alg=1 + fp8_e5m2
run_test "alg1_bf16_fp8e5m2" 2 128 35 bf16 0 1 0 rint

# Test 5: FP4 quantization
run_test "bf16_fp4e2m1" 2 128 40 bf16 0 0 0 rint

# Test 6: fp16 input
run_test "fp16_fp8e4m3" 2 128 36 fp16 0 0 0 rint

# Test 7: quant_alg=1 + fp16
run_test "alg1_fp16_fp8e4m3" 2 128 36 fp16 0 1 0 rint

# Test 8: boundary - all zeros
run_test "zeros_bf16_fp8e4m3" 2 128 36 bf16 3 0 0 rint

# Test 9: boundary - spike data
run_test "spike_bf16_fp8e4m3" 2 128 36 bf16 7 0 0 rint

echo "Quick test complete."
