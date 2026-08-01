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
generalization_ori_times="/mnt/workspace/gitCode/Nice_try/ops-nn-work/index/apply_top_k_top_p_with_sorted/tests/st/aclnnApplyTopKTopP/atk_output_V0/atk_aclnnApplyTopKTopP_single_topP_generalization_2026-07-28-20-17-25-047917/report/atk_aclnnApplyTopKTopP_single_topP_generalization_reports_2026-07-28-20-17-25.xlsx"
largeScale_ori_times="/mnt/workspace/gitCode/Nice_try/ops-nn-work/index/apply_top_k_top_p_with_sorted/tests/st/aclnnApplyTopKTopP/atk_output_V0/atk_aclnnApplyTopKTopP_single_topP_largeScale_2026-07-28-20-19-25-248461/report/atk_aclnnApplyTopKTopP_single_topP_largeScale_reports_2026-07-28-20-19-26.xlsx"
comprehensive_ori_times="/mnt/workspace/gitCode/Nice_try/ops-nn-work/index/apply_top_k_top_p_with_sorted/tests/st/aclnnApplyTopKTopP/atk_output_V0/atk_aclnnApplyTopKTopP_single_topP_comprehensive_2026-07-28-20-21-42-478035/report/atk_aclnnApplyTopKTopP_single_topP_comprehensive_reports_2026-07-28-20-21-43.xlsx"
cd "$HERE"

# Clean ATK cache to avoid SQLite corruption
# echo "Cleaning ATK cache..."
# rm -rf ~/.atk/ /tmp/atk* atk_output/

echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
echo "dev=$DEV max_task=$MAX_TASK"

# Run with controlled concurrency to balance speed and stability

# accuracy

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp \
#     --max_task "$MAX_TASK"

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp \
#     --max_task "$MAX_TASK"

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_comprehensive.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp \
#     --max_task "$MAX_TASK"

# performance

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_comprehensive.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# performance compare

atk node --backend pyaclnn --devices "$DEV" \
    node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$generalization_ori_times" \
    task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
    --max_task "$MAX_TASK" --performance_data 400,50,36

atk node --backend pyaclnn --devices "$DEV" \
    node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$largeScale_ori_times" \
    task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
    --max_task "$MAX_TASK" --performance_data 400,50,36

atk node --backend pyaclnn --devices "$DEV" \
    node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$comprehensive_ori_times" \
    task -c atk_aclnnApplyTopKTopP_single_topP_comprehensive.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
    --max_task "$MAX_TASK" --performance_data 400,50,36
