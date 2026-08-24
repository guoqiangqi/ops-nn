#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
LOG=package/run_remaining2.log
SUMMARY=package/verify_summary_remaining.md
TEMP=/tmp/opencode/replaced_files

echo "=== Remaining migration resumed $(date) ===" | tee "$LOG"

get_category() {
    local op=$1
    local dir=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | grep -v build | grep -v experimental | head -1)
    echo "$dir" | sed 's|^\./||' | awk -F/ '{print $1}'
}

build_op() {
    local op=$1
    local exp_flag=""
    if [ -d "experimental/activation/$op" ] || [ -d "experimental/norm/$op" ]; then
        exp_flag="--experimental"
    fi
    bash build.sh --soc=$SOC $exp_flag --ops=$op -j$J
}

save_md5() {
    local op=$1
    local outfile=$2
    find "build/binary/$SOC/bin/$SOC/$op/" -name "*.o" -exec md5sum {} \; 2>/dev/null \
        | sed "s|build/binary/$SOC/bin/$SOC/||" | sort > "$outfile"
}

revert_to_original() {
    while IFS= read -r f; do
        git checkout HEAD~1 -- "$f" 2>/dev/null
    done < /tmp/opencode/all_modified.txt
}

restore_from_temp() {
    while IFS= read -r f; do
        [ -f "$TEMP/$f" ] && cp "$TEMP/$f" "$f"
    done < /tmp/opencode/all_modified.txt
}

total=$(wc -l < /tmp/ops_final.txt)
idx=0

while IFS= read -r op; do
    [ -z "$op" ] && continue
    idx=$((idx+1))
    
    # 跳过已验证的
    if grep -q "^| $op |" "$SUMMARY" 2>/dev/null; then
        echo "[$idx/$total] $op (already done)" | tee -a "$LOG"
        continue
    fi
    
    mkdir -p "package/$op"
    category=$(get_category "$op")
    
    if [ -f "package/$op/A_before.md5" ]; then
        # Phase 3: 有 baseline，直接 build + diff
        echo "[$idx/$total] $op (has baseline)" | tee -a "$LOG"
        if build_op "$op" >"package/$op/build_after.log" 2>&1; then
            save_md5 "$op" "package/$op/B_after.md5"
            na=$(wc -l < "package/$op/A_before.md5")
            nb=$(wc -l < "package/$op/B_after.md5")
            if diff "package/$op/A_before.md5" "package/$op/B_after.md5" > "package/$op/diff.txt" 2>&1; then
                result="PASS"
            else
                result="DIFF"
            fi
        else
            na=$(wc -l < "package/$op/A_before.md5")
            nb=0
            result="FAIL(build)"
        fi
        echo "  [$result] A=$na B=$nb" | tee -a "$LOG"
        echo "| $op | $category | - | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
    else
        # Phase 4: 无 baseline，完整 4 步
        echo "[$idx/$total] $op (no baseline, full 4-step)" | tee -a "$LOG"
        
        # Step 1: revert + build baseline
        echo "  Step1: revert + baseline..." | tee -a "$LOG"
        revert_to_original
        if build_op "$op" >"package/$op/build_before.log" 2>&1; then
            save_md5 "$op" "package/$op/A_before.md5"
            na=$(wc -l < "package/$op/A_before.md5")
            echo "  baseline: $na .o files" | tee -a "$LOG"
        else
            echo "  [FAIL] baseline build" | tee -a "$LOG"
            restore_from_temp
            echo "| $op | $category | 否 | - | - | FAIL(baseline) | package/$op/ |" >> "$SUMMARY"
            continue
        fi
        
        # Step 2+3: restore + build after
        echo "  Step2: restore + build after..." | tee -a "$LOG"
        restore_from_temp
        if build_op "$op" >"package/$op/build_after.log" 2>&1; then
            save_md5 "$op" "package/$op/B_after.md5"
            nb=$(wc -l < "package/$op/B_after.md5")
        else
            nb=0
            echo "  [FAIL] after build" | tee -a "$LOG"
            echo "| $op | $category | 否 | $na | $nb | FAIL(build-after) | package/$op/ |" >> "$SUMMARY"
            continue
        fi
        
        # Step 4: diff
        if diff "package/$op/A_before.md5" "package/$op/B_after.md5" > "package/$op/diff.txt" 2>&1; then
            result="PASS"
        else
            result="DIFF"
        fi
        echo "  [$result] A=$na B=$nb" | tee -a "$LOG"
        echo "| $op | $category | 否 | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
    fi
done < /tmp/ops_final.txt

echo "=== Done $(date) ===" | tee -a "$LOG"
echo "PASS: $(grep -c '| PASS |' "$SUMMARY")" | tee -a "$LOG"
echo "FAIL: $(grep -c '| FAIL' "$SUMMARY")" | tee -a "$LOG"
echo "DIFF: $(grep -c '| DIFF |' "$SUMMARY")" | tee -a "$LOG"
