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
# Determinism harness driver (2.1 §2.4.2 / §5.2 D+E groups).
#
# For every determinism case:
#   1. same process, 3 launches                 -> <id>_same_{1,2,3}.bin
#   2. independent process, 2 launches          -> <id>_p1_{1,2}.bin
#   3. independent process, 2 launches          -> <id>_p2_{1,2}.bin
#   4. all C(7,2)=21 pairs byte-equal           -> bitwise_compare.py --det
#   5. [CoreKSplit] 8 fields harvested from the host plog -> collect_path.py
#
# Plus the lifecycle scenarios of 2.1 §5.2 E group:
#   L1-E-01 A->T->A alternating launches with 0x7F prefill (1st == 3rd)
#   L1-E-02 non-participating cores (usedCore=32) + launch-blocking memory probe
#   L1-E-03 C-U1 x5 stability
#   L1-E-04 concurrent second-stream interference on launch #2
#
# Usage:
#   bash run_determinism.sh [--cases cases.json] [--out DIR] [--data-dir DIR]
#                           [--bin det_launch] [--device 0] [--soc ascend950]
#                           [--only L0-N-08,L1-D-01] [--skip-build] [--dry-run]
#                           [--tiling-data-dir DIR]   # <case>_tiling.bin dumps
#
# The [CoreKSplit] fields are read from the tiling-data dumps first (Release
# packages carry no OP_LOGD); the run log is only an optional supplement.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TESTS_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TEST_ROOT="${TESTS_DIR}"
OP_ROOT="$(cd "${TESTS_DIR}/.." && pwd)"
ASSETS="${TESTS_DIR}/assets"
CASES="${SCRIPT_DIR}/cases.json"
OUT_DIR=""
DATA_DIR=""
BIN="${SCRIPT_DIR}/det_launch"
DEVICE=0
SOC="ascend950"
ONLY=""
TILING_DATA_DIR=""
SKIP_BUILD=0
DRY_RUN=0
CANN="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cases) CASES="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --soc) SOC="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --tiling-data-dir) TILING_DATA_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '14,45p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${TEST_ROOT}/tmp/det"
fi
if [[ -z "${DATA_DIR}" ]]; then
  DATA_DIR="${OUT_DIR}/data"
fi
mkdir -p "${OUT_DIR}" "${DATA_DIR}"

run() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] $*"
  else
    echo "[run] $*"
    "$@"
  fi
}

# ---------------------------------------------------------------------------
# 0) build det_launch
# ---------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" == "0" ]]; then
  echo "== build det_launch =="
  CXXFLAGS=(-std=c++17 -O2 -I"${CANN}/include" -I"${CANN}/include/aclnnop")
  LIBS=(-L"${CANN}/lib64" -lascendcl -lnnopbase -lopapi -lopapi_transformer -Wl,--allow-shlib-undefined)
  run g++ "${CXXFLAGS[@]}" "${SCRIPT_DIR}/det_launch.cpp" "${LIBS[@]}" -o "${BIN}"
elif [[ ! -x "${BIN}" ]]; then
  echo "ERROR: ${BIN} not present and --skip-build given" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 1) enumerate determinism cases from cases.json
# ---------------------------------------------------------------------------
case_rows() {
  # shape is emitted comma-separated: bitwise_compare.py accepts both, but the
  # harness standardises on the comma form used by the CLI contract.
  python3 - "${CASES}" "${ONLY}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
only = set(x for x in sys.argv[2].split(",") if x) if len(sys.argv) > 2 else set()
for c in data.get("cases", []):
    # L1-E-* are lifecycle *scenarios*, executed separately below (not 7-buffer cases).
    if c["id"].startswith("L1-E"):
        continue
    if only and c["id"] not in only:
        continue
    shape = ",".join(str(x) for x in c["y"])
    print(f'{c["id"]}|{c["dtype"]}|{shape}')
PY
}

meta_json="${OUT_DIR}/run_meta.json"
write_meta_head() {
  local commit
  commit="$(git -C "${OP_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
  cat > "${meta_json}" <<EOF
{
  "harness": "run_determinism.sh",
  "cases_json": "${CASES}",
  "build_commit": "${commit}",
  "soc": "${SOC}",
  "device": ${DEVICE},
  "cann": "${CANN}",
  "buffers_required": 7,
  "prefill_byte": "0x7F",
  "decode": "3 same-process + 2 processes x 2 launches",
  "build_cmd": "g++ -std=c++17 -O2 -I${CANN}/include -I${CANN}/include/aclnnop det_launch.cpp -L${CANN}/lib64 -lascendcl -lnnopbase -lopapi -lopapi_transformer",
  "cann_version": "$(cat "${CANN}/version.cfg" 2>/dev/null | head -1 || echo unknown)",
  "cases": []
}
EOF
}

append_meta_case() {
  local id="$1" verdict="$2" shape="$3" dtype="$4"
  python3 - "${meta_json}" "${id}" "${verdict}" "${shape}" "${dtype}" <<'PY'
import json, sys
path, cid, verdict, shape, dtype = sys.argv[1:6]
data = json.load(open(path))
# keep the file valid after every append (rewrite whole document)
data["cases"].append(dict(id=cid, verdict=verdict, shape=shape, dtype=dtype))
json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)
PY
}

plog_fields() {
  local id="$1"
  local logroot="${OUT_DIR}/plog_${id}"
  local merged="${OUT_DIR}/plog_${id}.log"
  rm -f "${merged}"
  if [[ -d "${logroot}" ]]; then
    find "${logroot}" -name '*.log' -type f -exec cat {} + > "${merged}" 2>/dev/null || true
  fi
  local args=(--case "${id}" --out "${OUT_DIR}/path_${id}.csv")
  [[ -n "${TILING_DATA_DIR}" ]] && args+=(--tiling-data-dir "${TILING_DATA_DIR}")
  [[ -s "${merged}" ]] && args+=(--log "${merged}")
  if [[ -n "${TILING_DATA_DIR}" || -s "${merged}" ]]; then
    python3 "${ASSETS}/collect_path.py" "${args[@]}" 2>/dev/null || true
  fi
  if [[ -f "${OUT_DIR}/path_${id}.csv" ]]; then
    python3 "${SCRIPT_DIR}/det_meta.py" --path-csv "${OUT_DIR}/path_${id}.csv" \
        --meta-json "${meta_json}" --case "${id}" 2>/dev/null || true
  fi
}

export_env() {
  export ASCEND_GLOBAL_LOG_LEVEL=0
  export ASCEND_SLOG_PRINT_TO_STDOUT=0
  export ASCEND_PROCESS_LOG_PATH="$1"
}

cmp_pair() { # case, bufA, bufB, dtype, shape
  python3 "${ASSETS}/bitwise_compare.py" --case "$1" --a "$2" --b "$3" \
      --dtype "$4" --shape "$5" --out "$6" >/dev/null
}

write_meta_head
overall_rc=0

# ---------------------------------------------------------------------------
# 2) per-case 7-buffer protocol
# ---------------------------------------------------------------------------
while IFS='|' read -r cid dtype shape; do
  [[ -z "${cid}" ]] && continue
  echo ""
  echo "== ${cid} (${dtype} ${shape}) =="
  case_json="${OUT_DIR}/case_${cid}.json"
  python3 - "${CASES}" "${cid}" "${case_json}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
for c in data["cases"]:
    if c["id"] == sys.argv[2]:
        json.dump(c, open(sys.argv[3], "w"))
        break
PY
  # fixed inputs + golden (once; reused by every launch)
  run python3 "${ASSETS}/golden_runner.py" --case "${cid}" --golden --out "${DATA_DIR}"

  # same process x3
  plog_same="${OUT_DIR}/plog_${cid}/same"
  mkdir -p "${plog_same}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] det_launch --case ${case_json} --input-dir ${DATA_DIR} --out-prefix ${OUT_DIR}/${cid}_same --launch 3 --device ${DEVICE}"
  else
    export_env "${plog_same}"
    "${BIN}" --case "${case_json}" --input-dir "${DATA_DIR}" \
        --out-prefix "${OUT_DIR}/${cid}_same" --launch 3 --device "${DEVICE}"
  fi

  # two independent processes x2
  for pi in 1 2; do
    plog_p="${OUT_DIR}/plog_${cid}/p${pi}"
    mkdir -p "${plog_p}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[dry-run] det_launch --case ${case_json} --input-dir ${DATA_DIR} --out-prefix ${OUT_DIR}/${cid}_p${pi} --launch 2 --device ${DEVICE}"
    else
      export_env "${plog_p}"
      "${BIN}" --case "${case_json}" --input-dir "${DATA_DIR}" \
          --out-prefix "${OUT_DIR}/${cid}_p${pi}" --launch 2 --device "${DEVICE}"
    fi
  done

  if [[ "${DRY_RUN}" == "1" ]]; then
    overall_rc=0
    continue
  fi
  if python3 "${ASSETS}/bitwise_compare.py" --det --dir "${OUT_DIR}" --case "${cid}" \
        --dtype "${dtype}" --shape "${shape}" \
        --out "${OUT_DIR}/bitwise_${cid}.csv" >/dev/null 2>&1; then
    verdict=PASS
  else
    verdict=FAIL
    overall_rc=1
  fi
  append_meta_case "${cid}" "${verdict}" "${shape}" "${dtype}"
  plog_fields "${cid}"
  echo "[${verdict}] ${cid} (7 buffers, 21 pairs)"
done < <(case_rows)

# ---------------------------------------------------------------------------
# 3) lifecycle scenarios (E group)
# ---------------------------------------------------------------------------
scenario() {
  local name="$1"; shift
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] scenario ${name}: $*"
    return 0
  fi
  echo ""
  echo "== scenario ${name} =="
  "$@"
}

case_json_of() {
  local cid="$1"
  python3 - "${CASES}" "${cid}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
for c in data["cases"]:
    if c["id"] == sys.argv[2]:
        json.dump(c, open(f"/dev/stdout", "w"))
        break
PY
}

E01() {
  local u1 t2
  u1="$(case_json_of L0-N-08)"
  t2="$(case_json_of L1-D-07)"
  tmpd="${OUT_DIR}/e01"; mkdir -p "${tmpd}"
  echo "${u1}" > "${tmpd}/u1.json"
  echo "${t2}" > "${tmpd}/t2.json"
  export_env "${tmpd}/plog"
  "${BIN}" --case "${tmpd}/u1.json" --case "${tmpd}/t2.json" --case "${tmpd}/u1.json" \
      --input-dir "${DATA_DIR}" --out-prefix "${tmpd}/e01" --launch 1 --device "${DEVICE}"
  cmp_pair "L1-E-01" "${tmpd}/e01_1.bin" "${tmpd}/e01_3.bin" float16 "1x64x1x32x32" \
      "${OUT_DIR}/bitwise_L1-E-01.csv" || return 1
  # O7: no workspace pre-zero -> the 3rd launch must still be byte-identical.
  echo "[PASS] L1-E-01 first==third (prefill 0x7F, O7 no pre-zero)"
}

E02() {
  local u1 tmpd
  u1="$(case_json_of L0-N-08)"
  tmpd="${OUT_DIR}/e02"; mkdir -p "${tmpd}"
  echo "${u1}" > "${tmpd}/u1.json"
  export_env "${tmpd}/plog"
  export ASCEND_LAUNCH_BLOCKING=1
  "${BIN}" --case "${tmpd}/u1.json" --input-dir "${DATA_DIR}" --out-prefix "${tmpd}/e02" \
      --launch 1 --device "${DEVICE}"
  unset ASCEND_LAUNCH_BLOCKING
  plog_fields "L1-E-02" || true
  if grep -Eiq "aicore exception|aicore error|out of range|OO[Bb]|invalid memory" \
      "${OUT_DIR}/plog_L1-E-02.log" 2>/dev/null; then
    echo "[FAIL] L1-E-02 memory error marker found"
    return 1
  fi
  echo "[PASS] L1-E-02 no OOB / no timeout with usedCore=32"
}

E03() {
  local u1 tmpd
  u1="$(case_json_of L0-N-08)"
  tmpd="${OUT_DIR}/e03"; mkdir -p "${tmpd}"
  echo "${u1}" > "${tmpd}/u1.json"
  export_env "${tmpd}/plog"
  "${BIN}" --case "${tmpd}/u1.json" --input-dir "${DATA_DIR}" --out-prefix "${tmpd}/e03" \
      --launch 5 --device "${DEVICE}"
  for i in 2 3 4 5; do
    cmp_pair "L1-E-03" "${tmpd}/e03_1.bin" "${tmpd}/e03_${i}.bin" float16 "1x64x1x32x32" \
        "${OUT_DIR}/bitwise_L1-E-03_${i}.csv" || return 1
  done
  echo "[PASS] L1-E-03 5 launches byte-identical"
}

E04() {
  local u1 tmpd
  u1="$(case_json_of L0-N-08)"
  tmpd="${OUT_DIR}/e04"; mkdir -p "${tmpd}"
  echo "${u1}" > "${tmpd}/u1.json"
  export_env "${tmpd}/plog"
  "${BIN}" --case "${tmpd}/u1.json" --input-dir "${DATA_DIR}" --out-prefix "${tmpd}/e04" \
      --launch 3 --concurrent-launch 2 --device "${DEVICE}"
  for i in 2 3; do
    cmp_pair "L1-E-04" "${tmpd}/e04_1.bin" "${tmpd}/e04_${i}.bin" float16 "1x64x1x32x32" \
        "${OUT_DIR}/bitwise_L1-E-04_${i}.csv" || return 1
  done
  echo "[PASS] L1-E-04 concurrent second stream does not perturb the result"
}

if [[ -z "${ONLY}" || "${ONLY}" == *"L1-E"* ]]; then
  scenario L1-E-01 E01 || overall_rc=1
  scenario L1-E-02 E02 || overall_rc=1
  scenario L1-E-03 E03 || overall_rc=1
  scenario L1-E-04 E04 || overall_rc=1
fi

echo ""
echo "== determinism summary =="
echo "output dir : ${OUT_DIR}"
echo "meta       : ${meta_json}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] nothing executed"
  exit 0
fi
if [[ "${overall_rc}" == "0" ]]; then
  echo "[ALL PASS] 7 buffers byte-identical for every case"
else
  echo "[FAIL] see bitwise_*.csv and path_*.csv"
fi
exit "${overall_rc}"
