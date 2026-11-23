#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN Open Software License Agreement Version 2.0
# ----------------------------------------------------------------------------
#
# 测试专用 tiling 注入集驱动（2.1 v1.8 §5.5）。
#
# 与产品路径解耦：只改 harness 的 304B tiling blob 并显式分配 workspace，产品
# CalcCoreKSplit/GetWorkspaceSize 不变（同 shape 常规运行仍 enable=0/wspK=0）。
#
# 步骤（每 case）：
#   1) gen_inputs.py：固定输入 + CPU golden
#   2) patch_tiling.py：基线 dump -> 注入 blob（8 字段 + reservedK）
#   3) dl_host：baseline（enable=0, blockDim=baseBlockDim）x1  -> P4 基线
#   4) dl_host：injected（blockDim=usedCore）同进程 x3 + 2 进程 x2 -> 7 缓冲
#   5) assert_inject.py：I-a..I-f
#
# 用法：
#   bash run_inject.sh --base-dir <tiling dumps> --out <dir> [--dry-run]
#        [--kernel-bin <fp16 .o>] [--kernel-bin-bf16 <bf16 .o>] [--device 0]
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TESTS="$(cd "${HERE}/../../.." && pwd)"
OUT=""
BASE_DIR=""
DEVICE=0
DRY=0
KERNEL_FP16=""
KERNEL_BF16=""
KERNEL_NAME_FP16="Conv3DBackpropInputV2_NCDHW_NCDHW_FP16_FP16_NCDHW_high_performance_16777217"
KERNEL_NAME_BF16="Conv3DBackpropInputV2_NCDHW_NCDHW_BF16_BF16_NCDHW_high_performance_16777217"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --base-dir) BASE_DIR="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --kernel-bin) KERNEL_FP16="$2"; shift 2 ;;
    --kernel-bin-bf16) KERNEL_BF16="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '10,32p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "${OUT}" ] || { echo "ERROR: --out required" >&2; exit 2; }
mkdir -p "${OUT}/data" "${OUT}/run" "${OUT}/blobs" "${OUT}/base"

# 1) 输入 + golden
if [[ "${DRY}" == "0" ]]; then
  python3 "${HERE}/gen_inputs.py" --out "${OUT}/data"
else
  echo "[dry-run] python3 gen_inputs.py --out ${OUT}/data"
fi

# 2) 注入 blob（需要基线 dump；由 host UT 的 CORESPLIT_TILING_DUMP_DIR 生成）
if [[ -n "${BASE_DIR}" && -d "${BASE_DIR}" ]]; then
  if [[ "${DRY}" == "0" ]]; then
    python3 "${HERE}/patch_tiling.py" --base-dir "${BASE_DIR}" --out-dir "${OUT}/blobs" --all
  else
    echo "[dry-run] patch_tiling.py --base-dir ${BASE_DIR} --out-dir ${OUT}/blobs --all"
  fi
else
  echo "[warn] --base-dir not provided; injection blobs cannot be produced" >&2
fi

# 2b) 编译 dl_host（仅测试 harness，不链产品 tiling）
if [[ "${DRY}" == "0" && ! -x "${HERE}/dl_host" ]]; then
  source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}/set_env.sh" >/dev/null 2>&1 || true
  g++ -std=c++17 -O2 -I"${ASCEND_HOME_PATH}/include" -I"${ASCEND_HOME_PATH}/include/acl" \
      "${HERE}/dl_host.cpp" -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o "${HERE}/dl_host" \
    || { echo "[blocked] dl_host build failed" >&2; exit 3; }
fi

# 3) 逐 case 运行（真机）
if [[ "${DRY}" == "0" && -n "${KERNEL_FP16}" && -n "${BASE_DIR}" ]]; then
  python3 - "${HERE}/cases.json" <<'PY' > "${OUT}/cases.txt"
import json, sys
for c in json.load(open(sys.argv[1]))["cases"]:
    print("|".join(str(x) for x in (c["id"], c["dtype"], c["blockDim"], c["baseBlockDim"],
                                    c["wspK"], c["required"])))
PY
  while IFS='|' read -r id dt bd bbd wsp req; do
    kbin="${KERNEL_FP16}"; kname="${KERNEL_NAME_FP16}"
    if [[ "${dt}" == "bfloat16" ]]; then kbin="${KERNEL_BF16}"; kname="${KERNEL_NAME_BF16}"; fi
    [[ -n "${kbin}" && -f "${kbin}" ]] || { echo "[blocked] ${id}: kernel bin missing"; continue; }
    yb=$(python3 -c "import json;c=[x for x in json.load(open('${HERE}/cases.json'))['cases'] if x['id']=='${id}'][0];import math;print(math.prod(c['y'])*(2 if c['dtype']!='float32' else 4))")
    fb=$(python3 -c "import json,math;c=[x for x in json.load(open('${HERE}/cases.json'))['cases'] if x['id']=='${id}'][0];print(math.prod(c['filter'])*(2 if c['dtype']!='float32' else 4))")
    db=$(python3 -c "import json,math;c=[x for x in json.load(open('${HERE}/cases.json'))['cases'] if x['id']=='${id}'][0];print(math.prod(c['dy'])*(2 if c['dtype']!='float32' else 4))")
    # baseline（enable=0）用于 P4
    if [[ -f "${BASE_DIR}/${id}_tiling.bin" ]]; then
      "${HERE}/dl_host" --input-dir "${OUT}/data" --case-id "${id}" \
        --tiling "${BASE_DIR}/${id}_tiling.bin" --bin "${kbin}" --kernel "${kname}" \
        --out-prefix "${OUT}/base/${id}_base" --y-bytes "${yb}" --filter-bytes "${fb}" \
        --dy-bytes "${db}" --wsp-bytes 0 --block-dim "${bbd}" --launch 1 --device "${DEVICE}" \
        >> "${OUT}/baseline.log" 2>&1 || echo "[blocked] ${id}: baseline launch failed"
    fi
    blob="${OUT}/blobs/${id}_inject_tiling.bin"
    [[ -f "${blob}" ]] || { echo "[blocked] ${id}: inject blob missing"; continue; }
    "${HERE}/dl_host" --input-dir "${OUT}/data" --case-id "${id}" \
      --tiling "${blob}" --bin "${kbin}" --kernel "${kname}" \
      --out-prefix "${OUT}/run/${id}_same" --y-bytes "${yb}" --filter-bytes "${fb}" \
      --dy-bytes "${db}" --wsp-bytes "${wsp}" --block-dim "${bd}" --launch 3 --device "${DEVICE}" \
      >> "${OUT}/inject.log" 2>&1 || echo "[blocked] ${id}: injected launch failed"
    for pi in 1 2; do
      "${HERE}/dl_host" --input-dir "${OUT}/data" --case-id "${id}" \
        --tiling "${blob}" --bin "${kbin}" --kernel "${kname}" \
        --out-prefix "${OUT}/run/${id}_p${pi}" --y-bytes "${yb}" --filter-bytes "${fb}" \
        --dy-bytes "${db}" --wsp-bytes "${wsp}" --block-dim "${bd}" --launch 2 --device "${DEVICE}" \
        >> "${OUT}/inject.log" 2>&1 || echo "[blocked] ${id}: injected p${pi} launch failed"
    done
    # assert（缺失缓冲会被判 FAIL/BLOCKED，不静默通过）
    python3 "${HERE}/assert_inject.py" --case "${id}" --run-dir "${OUT}/run" \
      --baseline-dir "${OUT}/base" --out "${OUT}/inject_report.csv" || true
  done < "${OUT}/cases.txt"
else
  echo "[dry-run/blocked] 真机执行需 --base-dir 与 --kernel-bin（fp16/bf16 .o）且已编译 dl_host"
fi
echo "inject outputs: ${OUT}"
