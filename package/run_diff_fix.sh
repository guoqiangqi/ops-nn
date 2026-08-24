#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
LOG=package/run_diff_fix.log
SUMMARY=package/verify_summary_remaining.md

echo "=== DIFF fix started $(date) ===" | tee "$LOG"

for op in elu group_norm log_softmax_grad log_softmax_v2 sigmoid softmax_v2; do
    echo "[$op]" | tee -a "$LOG"
    category=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | grep -v build | grep -v experimental | head -1 | sed 's|^\./||' | awk -F/ '{print $1}')
    
    # 编译
    bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_after.log" 2>&1
    if [ $? -ne 0 ]; then
        echo "  [FAIL] build" | tee -a "$LOG"
        sed -i "/^| $op |/d" "$SUMMARY"
        echo "| $op | $category | - | - | - | FAIL(build) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    
    # 查找产物目录（可能 snake_case 或 CamelCase）
    bindir=$(find "build/binary/$SOC/bin/$SOC/" -maxdepth 1 -type d -iname "*${op}*" 2>/dev/null | head -1)
    if [ -z "$bindir" ]; then
        echo "  [WARN] no binary dir found for $op" | tee -a "$LOG"
        # 搜索所有 .o 文件名包含算子名的
        find "build/binary/$SOC/bin/$SOC/" -name "*.o" 2>/dev/null | head -5
        continue
    fi
    echo "  bindir: $bindir" | tee -a "$LOG"
    
    # 保存 B_after.md5（路径用相对路径，与 A_before.md5 格式一致）
    find "$bindir" -name "*.o" -exec md5sum {} \; 2>/dev/null \
        | sed "s|build/binary/$SOC/bin/$SOC/||" | sort > "package/$op/B_after.md5"
    nb=$(wc -l < "package/$op/B_after.md5")
    na=$(wc -l < "package/$op/A_before.md5")
    
    # diff
    if diff "package/$op/A_before.md5" "package/$op/B_after.md5" > "package/$op/diff.txt" 2>&1; then
        result="PASS"
    else
        result="DIFF"
        echo "  diff:" | tee -a "$LOG"
        cat "package/$op/diff.txt" | head -10 | tee -a "$LOG"
    fi
    echo "  [$result] A=$na B=$nb" | tee -a "$LOG"
    sed -i "/^| $op |/d" "$SUMMARY"
    echo "| $op | $category | - | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
done

echo "=== DIFF fix done $(date) ===" | tee -a "$LOG"
echo "PASS: $(grep -c '| PASS |' "$SUMMARY")" | tee -a "$LOG"
echo "DIFF: $(grep -c '| DIFF |' "$SUMMARY")" | tee -a "$LOG"
echo "FAIL: $(grep -c '| FAIL' "$SUMMARY")" | tee -a "$LOG"
