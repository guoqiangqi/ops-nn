#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
RERUN_FILE=package/rerun_list.txt
SUMMARY=package/verify_summary.md
LOG=package/run_rerun.log

echo "=== Rerun started $(date) ===" | tee "$LOG"

total=$(wc -l < "$RERUN_FILE")
idx=0

while IFS= read -r op; do
    [ -z "$op" ] && continue
    idx=$((idx+1))
    echo "[$idx/$total] Processing: $op" | tee -a "$LOG"

    # 修正: 排除 build/ 和 experimental/
    opdir=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | grep -v build | grep -v experimental | head -1)
    if [ -z "$opdir" ]; then
        echo "  [SKIP] no op_kernel dir" | tee -a "$LOG"
        continue
    fi
    category=$(echo "$opdir" | sed 's|^\./||' | awk -F/ '{print $1}')
    mkdir -p "package/$op"

    nfiles=$(grep -rl "MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" 2>/dev/null | wc -l)
    echo "  dir: $opdir, MicroAPI files: $nfiles" | tee -a "$LOG"

    # Step 1: baseline
    git stash >/dev/null 2>&1
    if ! bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_before.log" 2>&1; then
        echo "  [FAIL] build before" | tee -a "$LOG"
        git stash pop >/dev/null 2>&1
        # 更新 summary 中的该行
        sed -i "/^| $op |/d" "$SUMMARY"
        echo "| $op | $category | $nfiles | - | - | FAIL(编译失败-baseline) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    find "build/binary/$SOC/bin/$SOC/$op/" -name "*.o" -exec md5sum {} \; 2>/dev/null \
        | sed "s|build/binary/$SOC/bin/$SOC/||" | sort > "package/$op/A_before.md5"
    git stash pop >/dev/null 2>&1
    na=$(wc -l < "package/$op/A_before.md5")
    echo "  baseline: $na .o files" | tee -a "$LOG"

    # Step 2: 替换 (如果还有 MicroAPI)
    if [ "$nfiles" -gt 0 ]; then
        grep -rl "MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" | xargs -r sed -i 's/MicroAPI::/Reg::/g'
        resid=$(grep -r "MicroAPI" "$opdir/" 2>/dev/null | grep -v "namespace MicroAPI" | wc -l)
        echo "  replaced, residual (excl namespace alias): $resid" | tee -a "$LOG"
    else
        echo "  already replaced, skipping substitution" | tee -a "$LOG"
    fi

    # Step 3: after build
    if ! bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_after.log" 2>&1; then
        echo "  [FAIL] build after" | tee -a "$LOG"
        sed -i "/^| $op |/d" "$SUMMARY"
        echo "| $op | $category | $nfiles | $na | - | FAIL(改后编译失败) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    find "build/binary/$SOC/bin/$SOC/$op/" -name "*.o" -exec md5sum {} \; 2>/dev/null \
        | sed "s|build/binary/$SOC/bin/$SOC/||" | sort > "package/$op/B_after.md5"
    nb=$(wc -l < "package/$op/B_after.md5")
    echo "  after: $nb .o files" | tee -a "$LOG"

    # Step 4: diff
    if diff "package/$op/A_before.md5" "package/$op/B_after.md5" > "package/$op/diff.txt" 2>&1; then
        result="PASS"
    else
        result="DIFF"
    fi
    echo "  [$result]" | tee -a "$LOG"
    # 更新 summary: 删除旧行，追加新行
    sed -i "/^| $op |/d" "$SUMMARY"
    echo "| $op | $category | $nfiles | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
done < "$RERUN_FILE"

echo "=== Rerun done $(date) ===" | tee -a "$LOG"
