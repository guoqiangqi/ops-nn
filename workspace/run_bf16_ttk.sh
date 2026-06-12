#!/bin/bash
# SparseApplyRMSProp bfloat16 TTK 测试
# bf16+int32: test_073 (0-based index 72)
# bf16+int64: test_091 (0-based index 90)

CANN_PATH=/home/developer/Ascend/cann-9.1.0-beta.1
TTK_PATH=/workspace/gen_simt_code/../ops-test-kit
PROJECT_ROOT=/workspace/gen_simt_code

source ${CANN_PATH}/set_env.sh
rm -rf ${TTK_PATH}/kernel_meta

cd /workspace/ops-test-kit/
python3 -m ttk kernel \
    -i ${PROJECT_ROOT}/outputs/sparse_apply_rms_prop/test_case/03_sparse_apply_rms_prop_blackbox_tse.csv \
    --plugin=${PROJECT_ROOT}/outputs/sparse_apply_rms_prop/golden/ \
    --ti=72\
    --proc-no-reuse \
    -b=release -d=false -c=false -s=false --pc=1
cd -
