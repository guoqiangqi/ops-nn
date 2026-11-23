#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# Offline self-check for the core-K-split test assets.  No NPU / operator package
# required — every step runs on CPU.
#
#   bash run_streamk_selftest.sh [--with-ut] [--out DIR]
#
# Steps:
#   1. case table: 61 ST count / level split / schema / arithmetic
#   2. golden: independent definition check (naive scatter-accumulate reference)
#   3. golden_metrics P1/P2/P3 + authoritative-vs-loose divergence
#   4. bitwise_compare (P0/P5 model) and diff_distribution (P4 + T-S1/T-S2)
#   5. collect_path ([CoreKSplit] 8 fields)
#   6. perf framework (parse -> aggregate -> median/dispersion -> report)
#   7. UT-U4 reduction tree proof
#   8. white-box: case table + branch inventory + tilingkey matrix
#   9. optional: arch35 host UT binary (--with-ut, incl. CoresplitWb*/CoresplitKernel*)
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS="${HERE}/assets"
OUT="${HERE}/tmp/selftest"  # repo-local temp (ignored by tests/.gitignore)
WITH_UT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-ut) WITH_UT=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '16,30p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "${OUT}"
rc=0
step() { echo ""; echo "=== $* ==="; }

step "1/9 case table"
python3 "${ASSETS}/streamk_cases.py" --check || rc=1
python3 "${ASSETS}/streamk_cases.py" --emit >/dev/null

step "2/9 golden independent definition check"
python3 "${ASSETS}/golden_runner.py" --selfcheck --out "${OUT}/golden" || rc=1

step "3/9 golden_metrics authoritative assertions"
python3 "${ASSETS}/golden_metrics.py" --selftest || rc=1

step "4/9 bitwise_compare + diff_distribution"
python3 "${ASSETS}/bitwise_compare.py" --selftest || rc=1
python3 "${ASSETS}/diff_distribution.py" --selftest || rc=1

step "5/9 collect_path"
python3 "${ASSETS}/collect_path.py" --selftest || rc=1

step "6/9 perf framework"
python3 "${HERE}/perf/perf_collect.py" --self-test || rc=1

step "7/9 UT-U4 reduction tree proof"
bash "${HERE}/ut/op_kernel/core_ksplit_reduction_tree/run.sh" "${OUT}/reduction_tree_proof.json" || rc=1

step "8/9 white-box inventory + anchored branch matrix + injection set"
python3 "${ASSETS}/whitebox_cases.py" --check || rc=1
python3 "${ASSETS}/whitebox_cases.py" --emit >/dev/null || rc=1
# v1.8 P-2: anchored matrix (no line numbers) + case counts 61 ST / 4(+1 optional) INJ
python3 "${HERE}/whitebox_cases/branch_matrix.py" --check || rc=1
python3 "${HERE}/whitebox_cases/branch_matrix.py" --emit >/dev/null || rc=1
python3 "${HERE}/whitebox_cases/tilingkey_matrix.py" --check || rc=1
python3 "${HERE}/whitebox_cases/tilingkey_matrix.py" --emit >/dev/null || rc=1
python3 "${HERE}/st/arch35/coresplit_inject/patch_tiling.py" --check || rc=1
python3 "${HERE}/st/arch35/coresplit_inject/patch_tiling.py" --selftest >/dev/null || rc=1
python3 - "${HERE}/st/arch35/coresplit_inject/cases.json" "${HERE}/assets/streamk_cases.py" <<'PYEOF' || rc=1
import json, runpy, sys
inj = json.load(open(sys.argv[1]))["cases"]
req = [c for c in inj if c.get("required")]
assert len(req) == 4 and len(inj) == 5, f"INJ cases {len(req)}/4, {len(inj)}/5"
mod = runpy.run_path(sys.argv[2])
cases = mod["CASES"]
legacy = len(mod["LEGACY_IDS"])
b05 = [c for c in cases if c["id"].startswith("L1-B-05")]
total = legacy + len(cases) - (len(b05) - 1)
assert total == 61, f"ST cases {total} != 61"
assert all(c["expect"].get("enable") == 0 for c in cases), "v1.8 requires enable=0"
print(f"[selftest] case counts: ST={total} (L0 24 / L1 21 / L2 16), INJ={len(req)} required + {len(inj)-len(req)} optional")
PYEOF

if [[ "${WITH_UT}" == "1" ]]; then
  step "9/9 optional: arch35 host UT (Coresplit*)"
  BIN="$(find "${HERE}/../../../build" -name nn_op_host_ut -type f 2>/dev/null | head -1 || true)"
  if [[ -z "${BIN}" ]]; then
    echo "SKIP: nn_op_host_ut not built (run: bash build.sh -u --ophost --noexec --soc=ascend950 --ops=conv3d_backprop_input_v2)"
  else
    "${BIN}" --gtest_filter='CoresplitUtU1.*:CoresplitUtU2.*:CoresplitUtU3.*:CoresplitReduceUt.*:CoresplitWb*.*:CoresplitKernel*.*' || rc=1
  fi
fi

echo ""
if [[ "${rc}" == "0" ]]; then
  echo "[SELFTEST PASS] all offline checks passed (outputs under ${OUT})"
else
  echo "[SELFTEST FAIL] see output above"
fi
exit "${rc}"
