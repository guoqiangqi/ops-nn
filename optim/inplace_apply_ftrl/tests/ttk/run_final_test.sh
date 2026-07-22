#!/bin/bash
# TTK 最终批跑测试脚本

set -e

# 环境变量设置（参照 v2 测试脚本）
export PATH="/workspace/miniconda3/envs/npu/bin:/usr/local/cmake/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HOME=/root
source /workspace/Ascend/ascend-toolkit/set_env.sh

CANN=/workspace/Ascend/cann-9.1.0
VTBE=$CANN/opp/vendors/custom_nn/op_impl/ai_core/tbe
BTBE=$CANN/opp/built-in/op_impl/ai_core/tbe
SP=$CANN/python/site-packages
export TTK_ROOT=/workspace/ops-test-kit
export PYTHONPATH=$VTBE:$BTBE:$SP:$TTK_ROOT:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH

# 测试目录
TEST_DIR=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk
GOLDEN_PY=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/assets/golden.py

# 清理旧的结果和 kernel_meta
echo "清理旧结果和 kernel_meta..."
cd $TEST_DIR
rm -rf kernel_meta
rm -f result_final.csv result_recheck_final.csv

# 从 TTK_ROOT 启动（避免 kernel_meta 路径问题）
cd $TTK_ROOT

echo "==========================================="
echo "阶段 1: 全量批跑测试（419 条用例）"
echo "==========================================="
python3 -m ttk aclnn \
    -i ${TEST_DIR}/inplace_apply_ftrl_filtered.csv \
    -o ${TEST_DIR}/result_final.csv \
    --pc=4 \
    --proc-no-reuse \
    --warmup false \
    --plugin ${GOLDEN_PY}

echo ""
echo "==========================================="
echo "阶段 2: 失败用例串行二次确认"
echo "==========================================="

# 提取失败用例
FAILED_COUNT=$(tail -n +2 ${TEST_DIR}/result_final.csv | grep -c ",FAIL," || true)
echo "失败用例数: $FAILED_COUNT"

if [ "$FAILED_COUNT" -gt 0 ]; then
    # 提取失败用例的 testcase_name
    tail -n +2 ${TEST_DIR}/result_final.csv | grep ",FAIL," | cut -d',' -f1 > ${TEST_DIR}/_fail_names_final.txt

    # 从原始 CSV 提取失败用例完整行
    head -1 ${TEST_DIR}/inplace_apply_ftrl_filtered.csv > ${TEST_DIR}/_fail_cases_final.csv
    while read name; do
        grep "^${name}," ${TEST_DIR}/inplace_apply_ftrl_filtered.csv >> ${TEST_DIR}/_fail_cases_final.csv || true
    done < ${TEST_DIR}/_fail_names_final.txt

    echo "串行重测失败用例..."
    python3 -m ttk aclnn \
        -i ${TEST_DIR}/_fail_cases_final.csv \
        -o ${TEST_DIR}/result_recheck_final.csv \
        --pc=1 \
        --warmup false \
        --plugin ${GOLDEN_PY}
else
    echo "无失败用例，跳过重测"
    touch ${TEST_DIR}/result_recheck_final.csv
fi

echo ""
echo "==========================================="
echo "测试完成"
echo "==========================================="
echo "结果文件："
echo "  - result_final.csv: 全量测试结果（419 条）"
echo "  - result_recheck_final.csv: 失败用例重测结果"
