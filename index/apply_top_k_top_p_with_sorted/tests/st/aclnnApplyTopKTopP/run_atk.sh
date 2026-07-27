#!/bin/bash
# Run ATK accuracy on AngleV2 (aclnn pyaclnn vs cpu golden).
# Includes cleanup and controlled concurrency to avoid SQLite/FileNotFoundError issues.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# CANN environment
source /home/developer/Ascend/ascend-toolkit/set_env.sh

# Bridge: ATK's pyaclnn resolves a custom op via ${ASCEND_CUSTOM_OPP_PATH}/vendors/<name>/op_api/lib/
# libcust_opapi.so (vendor names from vendors/config.ini). So ASCEND_CUSTOM_OPP_PATH must be the PARENT
# of vendors/ (NOT the vendor dir itself), and a vendors/config.ini must list the vendor.
export ASCEND_CUSTOM_OPP_PATH="/home/developer/Ascend/cann-9.0.0/opp"

DEV="${DEV:-0}"
# Control concurrency: lower = fewer SQLite conflicts, higher = faster
# Default 4 is a good balance
MAX_TASK="${MAX_TASK:-3}"
cd "$HERE"

# Clean ATK cache to avoid SQLite corruption
# echo "Cleaning ATK cache..."
# rm -rf ~/.atk/ /tmp/atk* atk_output/

echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
echo "task=accuracy dev=$DEV max_task=$MAX_TASK"

# Run with controlled concurrency to balance speed and stability

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp \
#     --max_task "$MAX_TASK"

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file /mnt/workspace/gitCode/Nice_try/ops-nn-work/index/apply_top_k_top_p_with_sorted/tests/st/aclnnApplyTopKTopP/atk_output/ori_gen_prof/report/atk_aclnnApplyTopKTopP_single_topP_generalization_reports_2026-07-27-19-28-20.xlsx \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp \
#     --max_task "$MAX_TASK"

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

atk node --backend pyaclnn --devices "$DEV" \
    node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file /mnt/workspace/gitCode/Nice_try/ops-nn-work/index/apply_top_k_top_p_with_sorted/tests/st/aclnnApplyTopKTopP/atk_output/ori-lar-perf/report/atk_aclnnApplyTopKTopP_single_topP_largeScale_reports_2026-07-27-19-31-13.xlsx \
    task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
    --max_task "$MAX_TASK" --performance_data 400,50,36
