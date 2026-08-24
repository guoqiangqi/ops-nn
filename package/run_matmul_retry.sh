#!/bin/bash
set -u
cd /workspace/wyl/ops-nn_9686
SOC=ascend950
J=16
SUMMARY=package/verify_summary.md
LOG=package/run_matmul_retry.log

echo "=== Matmul retry started $(date) ===" | tee "$LOG"

for op in dual_level_quant_batch_matmul quant_batch_matmul_v4 weight_quant_batch_matmul_v2; do
    echo "[$op]" | tee -a "$LOG"
    opdir=$(find . -path "*/$op/op_kernel" -type d 2>/dev/null | grep -v build | head -1)
    category=matmul
    nfiles=$(grep -rl "MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" 2>/dev/null | wc -l)
    echo "  dir: $opdir, MicroAPI files: $nfiles" | tee -a "$LOG"

    # Step 1: baseline
    git stash >/dev/null 2>&1
    if ! bash build.sh --soc=$SOC --ops=$op -j$J >"package/$op/build_before.log" 2>&1; then
        echo "  [FAIL] build before" | tee -a "$LOG"
        git stash pop >/dev/null 2>&1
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
        # 同时修正 namespace alias
        grep -rl "namespace MicroAPI" --include="*.h" --include="*.cpp" "$opdir/" | xargs -r sed -i 's/namespace MicroAPI = AscendC::MicroAPI;/namespace Reg = AscendC::Reg;/g; s/namespace MicroAPI = AscendC::Reg;/namespace Reg = AscendC::Reg;/g'
        resid=$(grep -r "MicroAPI" "$opdir/" 2>/dev/null | grep -v "namespace MicroAPI\|//\|/\*" | wc -l)
        echo "  replaced, residual (excl comments/alias): $resid" | tee -a "$LOG"
    else
        echo "  already replaced" | tee -a "$LOG"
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
    sed -i "/^| $op |/d" "$SUMMARY"
    echo "| $op | $category | $nfiles | $na | $nb | $result | package/$op/ |" >> "$SUMMARY"
done

echo "=== Matmul retry done $(date) ===" | tee -a "$LOG"
