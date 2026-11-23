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
# Performance A/B wrapper (2.1 §7.1).  8 shapes: C-U1/C-U2/C-U4 (U, 10% gate),
# C-T1'/C-T2'/C-T3' (T, no-regression), L2-16 (boundary), C-N1 (non-split control).
#
# Rounds: >=3 alternating rounds per shape; median + dispersion (MAD/IQR/CV);
# volatile cases (CV > 5% or spread > 10%) get extra rounds up to --max-rounds.
# Bottleneck decomposition: compute / load_in / store_out / scalar (+ other).
#
# Usage:
#   bash run_perf.sh --work-dir <../tmp/perf> \
#        --launch-cmd '<path>/det_launch --case {case} --device {device}' \
#        [--rounds 3] [--max-rounds 9] [--device 0] [--baseline baseline.json] \
#        [--profiler-script <ops-profiling>/scripts/msprof_profile_run.sh] [--dry-run]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR=""
LAUNCH_CMD=""
ROUNDS=3
MAX_ROUNDS=9
DEVICE=0
BASELINE=""
PROFILER=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --launch-cmd) LAUNCH_CMD="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --max-rounds) MAX_ROUNDS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --profiler-script) PROFILER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '17,30p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${WORK_DIR}" ]]; then
  echo "ERROR: --work-dir is required" >&2
  exit 2
fi
mkdir -p "${WORK_DIR}"

# 8 shapes must be present in the emitted case file
if ! python3 - "${SCRIPT_DIR}/perf_cases.jsonl" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
cases = data.get("cases", data)
need = {"C-U1", "C-U2", "C-U4", "C-T1'", "C-T2'", "C-T3'", "L2-16", "C-N1"}
got = {c["case"] for c in cases}
missing = need - got
if missing:
    print(f"missing perf shapes: {sorted(missing)}", file=sys.stderr)
    sys.exit(1)
print(f"[perf] {len(cases)} shapes: {sorted(got)}")
PY
then
  echo "ERROR: perf case table incomplete; re-run assets/streamk_cases.py --emit" >&2
  exit 1
fi

if [[ -z "${LAUNCH_CMD}" ]]; then
  echo "WARN: no --launch-cmd; only parsing existing --work-dir/rounds will be possible" >&2
fi

ARGS=(--work-dir "${WORK_DIR}" --out-dir "${WORK_DIR}" --rounds "${ROUNDS}"
      --max-rounds "${MAX_ROUNDS}" --device "${DEVICE}")
[[ -n "${LAUNCH_CMD}" ]] && ARGS+=(--launch-cmd "${LAUNCH_CMD}")
[[ -n "${BASELINE}" ]] && ARGS+=(--baseline-json "${BASELINE}")
[[ -n "${PROFILER}" ]] && ARGS+=(--profiler-script "${PROFILER}")
[[ "${DRY_RUN}" == "1" ]] && ARGS+=(--dry-run)

if [[ -n "${LAUNCH_CMD}" ]]; then
  python3 "${SCRIPT_DIR}/perf_collect.py" --collect "${ARGS[@]}"
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] collection commands printed; report not generated"
  exit 0
fi

python3 "${SCRIPT_DIR}/perf_collect.py" --report \
  --rounds-dir "${WORK_DIR}/rounds" --out-dir "${WORK_DIR}" \
  ${BASELINE:+--baseline-json "${BASELINE}"}

echo ""
echo "== perf outputs =="
echo "  ${WORK_DIR}/perf_rounds.csv   (per shape x per round, 4-dim breakdown)"
echo "  ${WORK_DIR}/perf_summary.json (median / MAD / IQR / CV + gates)"
echo "  ${WORK_DIR}/perf_report.md    (markdown, incl. bottleneck decomposition)"
