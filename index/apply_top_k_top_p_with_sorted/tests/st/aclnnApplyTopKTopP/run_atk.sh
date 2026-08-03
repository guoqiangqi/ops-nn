#!/bin/bash
# Run ATK accuracy on AngleV2 (aclnn pyaclnn vs cpu golden).
# Includes cleanup and controlled concurrency to avoid SQLite/FileNotFoundError issues.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# CANN environment
source /home/npu_user7/z00981887/Ascend/ascend-toolkit/set_env.sh

# Bridge: ATK's pyaclnn resolves a custom op via ${ASCEND_CUSTOM_OPP_PATH}/vendors/<name>/op_api/lib/
# libcust_opapi.so (vendor names from vendors/config.ini). So ASCEND_CUSTOM_OPP_PATH must be the PARENT
# of vendors/ (NOT the vendor dir itself), and a vendors/config.ini must list the vendor.
export ASCEND_CUSTOM_OPP_PATH="/home/npu_user7/z00981887/Ascend/cann/opp"

DEV="${DEV:-7}"
# Control concurrency: lower = fewer SQLite conflicts, higher = faster
# Default 4 is a good balance
MAX_TASK="${MAX_TASK:-3}"
generalization_ori_times=""
largeScale_ori_times=""
comprehensive_ori_times=""
# brcbVsCompare: Brcb/CompareSelect 路线决策分析用例集（252 case，batchSize/vocabSize/dtype/p 扫描）
# 第一次跑完 performance_device 后会生成基准 report，把实际 xlsx 路径填到下方变量再开 compare
brcbVsCompare_ori_times=""
# brcbVsCompare_p1verify: 规则F' Brcb甜点区间在 p=1.0 最坏情况下的稳健性验证（36 case，host 拿不到 p 值，规则必须对 p 鲁棒）
p1verify_ori_times=""
# brcbVsCompare_pUpperBound: 甜点区间 × p∈{0.9,0.95,0.99} 定点扫描（108 case），标定 Brcb 仍赢的 p 上界
pUpperBound_ori_times=""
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

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_p1verify.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_pUpperBound.json -p executor_aclnnApplyTopKTopP.py --task accuracy -cp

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

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_p1verify.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --performance_data 400,50,36 -wl "[35]"

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_pUpperBound.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --performance_data 400,50,36

# performance compare

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$generalization_ori_times" \
#     task -c atk_aclnnApplyTopKTopP_single_topP_generalization.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$largeScale_ori_times" \
#     task -c atk_aclnnApplyTopKTopP_single_topP_largeScale.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$comprehensive_ori_times" \
#     task -c atk_aclnnApplyTopKTopP_single_topP_comprehensive.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --max_task "$MAX_TASK" --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$brcbVsCompare_ori_times" \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --performance_data 400,50,36

# atk node --backend pyaclnn --devices "$DEV" \
#     node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$p1verify_ori_times" \
#     task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_p1verify.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
#     --performance_data 400,50,36

atk node --backend pyaclnn --devices "$DEV" \
    node --backend cpu --is_compare False node --backend pyaclnn --devices 0 --bm_file "$pUpperBound_ori_times" \
    task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_pUpperBound.json -p executor_aclnnApplyTopKTopP.py --task performance_device -cp \
    --performance_data 400,50,36
