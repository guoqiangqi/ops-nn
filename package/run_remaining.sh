#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
LOG=package/run_remaining.log
SUMMARY=package/verify_summary_remaining.md

echo "=== Remaining migration started $(date) ===" | tee "$LOG"

# ---- Phase 1: 替换所有剩余 MicroAPI ----
echo "Phase 1: Replacing ALL remaining MicroAPI..." | tee -a "$LOG"
find . \( -name "*.h" -o -name "*.cpp" \) | grep -v "build/" | grep -v "build_out/" | grep -v ".git/" | xargs sed -i \
  -e 's/MicroAPI::/Reg::/g' \
  -e 's/namespace MicroAPI = AscendC::MicroAPI;/namespace Reg = AscendC::Reg;/g' \
  -e 's/namespace MicroAPI = AscendC::Reg;/namespace Reg = AscendC::Reg;/g' \
  -e 's/using namespace AscendC::MicroAPI;/using namespace AscendC::Reg;/g' \
  -e 's/using namespace MicroAPI;/using namespace Reg;/g' \
  -e 's/using MicroAPI::/using Reg::/g'

residual=$(grep -rn "MicroAPI" --include="*.h" --include="*.cpp" . | grep -v "build/" | grep -v "build_out/" | grep -v ".git/" | grep -v "//\|/\*\|\*" | wc -l)
echo "  Residual (excl comments): $residual" | tee -a "$LOG"

# ---- Phase 2: 保存所有改动文件到临时目录 ----
echo "Phase 2: Saving modified files..." | tee -a "$LOG"
TEMP=/tmp/opencode/replaced_files
rm -rf "$TEMP" && mkdir -p "$TEMP"
git diff --name-only HEAD~1 > /tmp/opencode/all_modified.txt
saved=$(wc -l < /tmp/opencode/all_modified.txt)
echo "  Saved $saved files" | tee -a "$LOG"

# 保存到临时目录
while IFS= read -r f; do
  [ -f "$f" ] && mkdir -p "$TEMP/$(dirname "$f")" && cp "$f" "$TEMP/$f"
done < /tmp/opencode/all_modified.txt

# ---- 辅助函数 ----
get_category() {
    local op=$1
    local dir=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | grep -v build | grep -v experimental | head -1)
    echo "$dir" | sed 's|^\./||' | awk -F/ '{print $1}'
}

build_op() {
    local op=$1
    local exp_flag=""
    # experimental 算子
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

# ---- 汇总表初始化 ----
{
echo "| 算子 | 分类 | 有自身MicroAPI | A文件数 | B文件数 | 结果 | 产物路径 |"
echo "|------|------|---------------|---------|---------|------|----------|"
} > "$SUMMARY"

# ---- Phase 3: 有 A_before.md5 的算子（直接 build + diff）----
echo "Phase 3: Verifying operators with existing baseline..." | tee -a "$LOG"
total=$(wc -l < /tmp/ops_final.txt)
idx=0
while IFS= read -r op; do
    [ -z "$op" ] && continue
    idx=$((idx+1))
    
    if [ -f "package/$op/A_before.md5" ]; then
        echo "[$idx/$total] $op (has baseline)" | tee -a "$LOG"
        mkdir -p "package/$op"
        category=$(get_category "$op")
        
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
    fi
done < /tmp/ops_final.txt

# ---- Phase 4: 无 A_before.md5 的算子（完整 4 步）----
echo "Phase 4: Verifying operators WITHOUT baseline (full 4-step)..." | tee -a "$LOG"

# 辅助函数：revert 所有改动文件到 HEAD~1
revert_to_original() {
    while IFS= read -r f; do
        git checkout HEAD~1 -- "$f" 2>/dev/null
    done < /tmp/opencode/all_modified.txt
}

# 辅助函数：从临时目录恢复所有改动文件
restore_from_temp() {
    while IFS= read -r f; do
        [ -f "$TEMP/$f" ] && cp "$TEMP/$f" "$f"
    done < /tmp/opencode/all_modified.txt
}

while IFS= read -r op; do
    [ -z "$op" ] && continue
    idx=$((idx+1))
    
    if [ ! -f "package/$op/A_before.md5" ]; then
        echo "[$idx/$total] $op (no baseline, full 4-step)" | tee -a "$LOG"
        mkdir -p "package/$op"
        category=$(get_category "$op")
        
        # Step 1: revert to original, build baseline
        echo "  Step1: baseline..." | tee -a "$LOG"
        revert_to_original
        if build_op "$op" >"package/$op/build_before.log" 2>&1; then
            save_md5 "$op" "package/$op/A_before.md5"
            na=$(wc -l < "package/$op/A_before.md5")
            echo "  baseline: $na .o files" | tee -a "$LOG"
        else
            echo "  [FAIL] baseline build" | tee -a "$LOG"
            restore_from_temp
            echo "| $op | $category | 否(仅third_party依赖) | - | - | FAIL(baseline) | package/$op/ |" >> "$SUMMARY"
            continue
        fi
        
        # Step 2: restore all files from temp (with ALL replacements)
        echo "  Step2: restore + build after..." | tee -a "$LOG"
        restore_from_temp
        
        # Step 3: build after
        if build_op "$op" >"package/$op/build_after.log" 2>&1; then
            save_md5 "$op" "package/$op/B_after.md5"
            nb=$(wc -l < "package/$op/B_after.md5")
        else
            nb=0
            result="FAIL(build-after)"
            echo "  [FAIL] after build" | tee -a "$LOG"
            echo "| $op | $category | 否(仅third_party依赖) | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
            continue
        fi
        
        # Step 4: diff
        if diff "package/$op/A_before.md5" "package/$op/B_after.md5" > "package/$op/diff.txt" 2>&1; then
            result="PASS"
        else
            result="DIFF"
        fi
        echo "  [$result] A=$na B=$nb" | tee -a "$LOG"
        echo "| $op | $category | 否(仅third_party依赖) | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
    fi
done < /tmp/ops_final.txt

echo "=== Remaining migration done $(date) ===" | tee -a "$LOG"
echo "" | tee -a "$LOG"
echo "=== 最终统计 ===" | tee -a "$LOG"
echo "PASS: $(grep -c '| PASS |' "$SUMMARY")" | tee -a "$LOG"
echo "FAIL: $(grep -c '| FAIL' "$SUMMARY")" | tee -a "$LOG"
echo "DIFF: $(grep -c '| DIFF |' "$SUMMARY")" | tee -a "$LOG"
