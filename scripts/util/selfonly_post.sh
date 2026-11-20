#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -e
SHADOW=$1
SRC_ROOT=$2
ROOT_OPS=$3
VNAME=${4:-}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANNHOME=${CANN_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}}
MS=$CANNHOME/compiler/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself/makeself.sh
MR=$CANNHOME/compiler/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself/makeself-header.sh

if [[ "${OPS_NN_SELFONLY:-1}" == "0" ]]; then
  echo "[selfonly] disabled by OPS_NN_SELFONLY=0"
  exit 0
fi

RUN=$(ls -t "$SRC_ROOT"/build_out/*.run 2>/dev/null | head -1 || true)
if [[ -z "${RUN}" ]]; then
  echo "[selfonly][WARN] no run package found under $SRC_ROOT/build_out, skip"
  exit 0
fi
if [[ ! -f "$MS" || ! -f "$MR" ]]; then
  echo "[selfonly][WARN] makeself not found under $CANNHOME, skip repack"
  exit 0
fi

WORK="$SRC_ROOT/build/impl_only_selfonly"
rm -rf "$WORK"
mkdir -p "$WORK"

echo "[selfonly] root ops: $ROOT_OPS"

# 1) rebuild the ES library from pruned generated code
ESLIB="$WORK/libes_nn.so"
if [[ -d "$SHADOW/build/es_nn_build/generated_code" ]]; then
  bash "$HERE/regenerate_es.sh" "$SHADOW/build" "$ROOT_OPS" "$ESLIB" > "$WORK/es_regen.log" 2>&1 \
    || { echo "[selfonly][WARN] ES regeneration failed"; rm -f "$ESLIB"; }
fi

# 2) locate the payload WITHOUT extracting the .run: CPack keeps its staging tree
#    (<build_out>/_CPack_Packages/*/<pkg>/). Fall back to extracting when absent.
PAYLOAD=""
for pkgdir in $(find "$SRC_ROOT/build_out/_CPack_Packages" "$SHADOW/build_out/_CPack_Packages" \
                      -maxdepth 4 -type d -name packages 2>/dev/null); do
  cand=$(dirname "$pkgdir")
  if [[ -f "$cand/install.sh" && -d "$pkgdir/vendors" ]]; then
    PAYLOAD="$cand"
    break
  fi
done
if [[ -z "$PAYLOAD" ]]; then
  echo "[selfonly] CPack staging not found, fallback to extracting $RUN"
  PAYLOAD="$WORK/payload"
  "$RUN" --noexec --extract="$PAYLOAD" > /dev/null
fi
VENDOR=""
if [[ -n "$VNAME" && -d "$PAYLOAD/packages/vendors/${VNAME}_nn" ]]; then
  VENDOR="$PAYLOAD/packages/vendors/${VNAME}_nn"
fi
if [[ -z "$VENDOR" ]]; then
  # CPack 可能同时产出 <op>_nn（JIT 中间 vendor）与 --vendor_name 指定的 vendor，
  # 真正的包 vendor 一定带 op_proto 与 version.info
  for cand in "$PAYLOAD"/packages/vendors/*/; do
    if [[ -f "${cand}version.info" && -d "${cand}op_proto" ]]; then
      VENDOR="${cand%/}"
      break
    fi
  done
fi
if [[ -z "$VENDOR" ]]; then
  echo "[selfonly][WARN] vendor dir not found, skip"
  exit 0
fi

# 3) prune dependency artifacts in place and drop the rebuilt ES library in
python3 "$HERE/prune_vendor_pkg.py" --vendor-dir "$VENDOR" --op "$ROOT_OPS" > "$WORK/prune.log" 2>&1
if [[ -n "${OPS_NN_ALLOWED_TYPES_FILE:-}" && -f "${OPS_NN_ALLOWED_TYPES_FILE}" ]]; then
  mkdir -p "$VENDOR/op_impl/ai_core/tbe"
  cp -f "${OPS_NN_ALLOWED_TYPES_FILE}" "$VENDOR/op_impl/ai_core/tbe/"
fi

if [[ -f "$ESLIB" ]]; then
  while IFS= read -r es; do cp -f "$ESLIB" "$es"; done \
    < <(find "$VENDOR" -name libes_nn.so 2>/dev/null)
fi

# 4) repack the (already unpacked) payload and replace the package in build_out
( cd "$PAYLOAD" && bash "$MS" --header "$MR" --help-header ./help.info \
    --tar-format posix --gzip --complevel 4 --nomd5 --sha256 ./ "$WORK/selfonly.run" \
    "version:1.0" ./install.sh ) > "$WORK/repack.log" 2>&1
cp -f "$RUN" "$WORK/$(basename "$RUN").raw"
cp -f "$WORK/selfonly.run" "$RUN"

echo "[selfonly] package replaced: $RUN (payload: $PAYLOAD)"
{
  echo "=== [$ROOT_OPS] self-only audit ==="
  echo "ops-info : $(jq -r 'keys|join(",")' $(find "$VENDOR" -name aic-ascend950-ops-info.json | head -1) 2>/dev/null)"
  echo "kernels  : $(find "$VENDOR"/op_impl/ai_core/tbe/kernel -mindepth 2 -maxdepth 2 -type d 2>/dev/null | sed 's#.*/##' | grep -v ascend950 | tr '\n' ',')"
  echo "protoHdr : $(ls "$VENDOR"/op_proto/inc 2>/dev/null | tr '\n' ',')"
  echo "ascendc  : $(ls "$VENDOR"/op_impl/ai_core/tbe/*_impl/ascendc 2>/dev/null | tr '\n' ',')"
  echo "size     : $(du -h "$RUN" | cut -f1)"
} | tee "$WORK/audit.txt"
