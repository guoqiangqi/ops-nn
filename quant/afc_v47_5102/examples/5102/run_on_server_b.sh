#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANN_ENV=${CANN_ENV:-}
DEVICE_ID=${DEVICE_ID:-0}
REPEAT=${REPEAT:-1}
WARMUP=${WARMUP:-0}

step() { printf '\n========== [server B] %s ==========\n' "$1"; }
die() { echo "ERROR: $*" >&2; exit 1; }

step "1/4 load CANN runtime"
if [[ -n "$CANN_ENV" ]]; then
    [[ -f "$CANN_ENV" ]] || die "CANN_ENV does not exist: $CANN_ENV"
    set +u
    # shellcheck source=/dev/null
    source "$CANN_ENV"
    set -u
else
    for candidate in \
        /usr/local/Ascend/cann/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
        if [[ -f "$candidate" ]]; then
            set +u
            # shellcheck source=/dev/null
            source "$candidate"
            set -u
            CANN_ENV=$candidate
            break
        fi
    done
fi
command -v python3 >/dev/null 2>&1 || die "python3 is required on server B"
echo "CANN_ENV=${CANN_ENV:-already loaded by caller}"
command -v npu-smi >/dev/null 2>&1 && npu-smi info || true

step "2/4 verify transferred files"
cd "$SCRIPT_DIR"
sha256sum -c SHA256SUMS
mapfile -t OM_FILES < <(find model -maxdepth 1 -type f -name '*.om' -print)
[[ ${#OM_FILES[@]} -eq 1 ]] || die "expected exactly one OM under $SCRIPT_DIR/model, found ${#OM_FILES[@]}"
[[ -f case/case.json ]] || die "missing case/case.json"

step "3/4 execute AfcV475102 offline single-op model"
python3 run_afc_v47_5102.py \
    --case-dir case \
    --om "${OM_FILES[0]}" \
    --device "$DEVICE_ID" \
    --repeat "$REPEAT" \
    --warmup "$WARMUP"

step "4/4 complete"
echo "bundle=$SCRIPT_DIR"
