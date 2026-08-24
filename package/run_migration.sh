#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
OPS_FILE=package/op_list.txt
SUMMARY=package/verify_summary.md
LOG=package/run.log

echo "=== Migration started $(date) ===" | tee "$LOG"

{
echo "| 算子 | 分类 | 涉及文件数 | A文件数 | B文件数 | 结果 | 产物路径 |"
echo "|------|------|-----------|---------|---------|------|----------|"
} > "$SUMMARY"

total=$(wc -l < "$OPS_FILE")
idx=0

while IFS= read -r op; do
    [ -z "$op" ] && continue
    idx=$((idx+1))
    echo "[$idx/$total] Processing: $op" | tee -a "$LOG"

    opdir=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | head -1)
    if [ -z "$opdir" ]; then
        echo "  [SKIP] no op_kernel dir" | tee -a "$LOG"
        echo "| $op | - | - | - | - | SKIP(无op_kernel) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    category=$(echo "$opdir" | awk -F/ '{print $2}')
    mkdir -p "package/$op"

    nfiles=$(grep -rl "MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" 2>/dev/null | wc -l)
    if [ "$nfiles" -eq 0 ]; then
        echo "  [SKIP] no MicroAPI (already replaced?)" | tee -a "$LOG"
        echo "| $op | $category | 0 | - | - | SKIP(无MicroAPI) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    echo "  files: $nfiles, dir: $opdir" | tee -a "$LOG"

    # Step 1: baseline (stash -> build -> md5 -> pop)
    git stash >/dev/null 2>&1
    if ! bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_before.log" 2>&1; then
        echo "  [FAIL] build before" | tee -a "$LOG"
        git stash pop >/dev/null 2>&1
        echo "| $op | $category | $nfiles | - | - | FAIL(编译失败) | package/$op/ |" >> "$SUMMARY"
        continue
    fi
    find "build/binary/$SOC/bin/$SOC/$op/" -name "*.o" -exec md5sum {} \; 2>/dev/null \
        | sed "s|build/binary/$SOC/bin/$SOC/||" | sort > "package/$op/A_before.md5"
    git stash pop >/dev/null 2>&1
    na=$(wc -l < "package/$op/A_before.md5")
    echo "  baseline: $na .o files" | tee -a "$LOG"

    # Step 2: 替换 MicroAPI:: -> Reg::
    grep -rl "MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" | xargs -r sed -i 's/MicroAPI::/Reg::/g'
    resid=$(grep -r "MicroAPI" "$opdir/" 2>/dev/null | wc -l)
    echo "  replaced, residual: $resid" | tee -a "$LOG"

    # Step 3: after build
    if ! bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_after.log" 2>&1; then
        echo "  [FAIL] build after" | tee -a "$LOG"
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
    echo "| $op | $category | $nfiles | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
done < "$OPS_FILE"

echo "=== Migration done $(date) ===" | tee -a "$LOG"
