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

set -euo pipefail
OP=${1:-}; VENDOR=${2:-}; MODE=${3:-}
if [[ -z "${OP}" || -z "${VENDOR}" ]]; then
  echo "usage: build_selfonly_pkg.sh <op> <vendor_name> [extra build mode]" >&2
  exit 2
fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${SELFONLY_ROOT:-${PWD}/selfonly_work}
SRC=${OPS_NN_SRC:-$HERE/../..}
CANNHOME=${CANN_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}}
OUT=$ROOT/selfonly/$OP
MS=$CANNHOME/compiler/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself/makeself.sh
MR=$CANNHOME/compiler/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself/makeself-header.sh
mkdir -p $ROOT/logs $ROOT/pkgs
cd $SRC || exit 1
rm -rf build_out
echo "==================== build $OP $(date +%H:%M:%S) ===================="
bash build.sh --pkg $MODE --soc=ascend950 --vendor_name=$VENDOR --ops=$OP --no_dependency -j8 > $ROOT/logs/$OP.selfonly.build.log 2>&1 || { echo "FAIL build $OP"; exit 1; }
SHADOW=$SRC/build/impl_only_shadow
bash "$HERE/regenerate_es.sh" "$SHADOW/build" "$OP" "$ROOT/pkgs/${OP}.libes_nn.so" > $ROOT/logs/$OP.es_regen.log 2>&1 || echo "WARN es regen failed"
RUN=$(ls -t build_out/*.run | head -1)
cp -f "$RUN" $ROOT/pkgs/$VENDOR.raw.run
rm -rf "$OUT"; mkdir -p "$OUT/payload"
$ROOT/pkgs/$VENDOR.raw.run --noexec --extract=$OUT/payload >/dev/null
V=$(find "$OUT/payload/packages/vendors" -maxdepth 1 -mindepth 1 -type d | head -1)
if [ -z "$V" ] || [ ! -d "$V" ]; then echo "FAIL: vendor dir not found under $OUT/payload" >&2; exit 1; fi
python3 "$HERE/prune_vendor_pkg.py" --vendor-dir "$V" --op "$OP" > $ROOT/logs/$OP.prune.log 2>&1
if [ -f $ROOT/pkgs/${OP}.libes_nn.so ]; then
  ES=$(find "$V" -path "*op_proto/es/lib/linux/*/libes_nn.so" | head -1)
  [ -n "$ES" ] && cp -f $ROOT/pkgs/${OP}.libes_nn.so "$ES" && echo "[es] replaced libes_nn.so"
fi
cd $OUT/payload
bash $MS --header $MR --help-header ./help.info --tar-format posix --gzip --complevel 4 --nomd5 --sha256 ./ \
    $ROOT/pkgs/${OP}_selfonly.run "version:1.0" ./install.sh > $ROOT/logs/$OP.repack.log 2>&1
mkdir -p $OUT/install
$ROOT/pkgs/${OP}_selfonly.run --install-path=$OUT/install --force --quiet > $ROOT/logs/$OP.selfonly.install.log 2>&1
N=$(find $OUT/install/vendors -maxdepth 1 -mindepth 1 -type d | head -1)
{
  echo "=== $OP self-only package ==="
  echo "ops-info : $(jq -r 'keys|join(",")' $(find $N -name aic-ascend950-ops-info.json | head -1) 2>/dev/null)"
  echo "kernels  : $(find $N/op_impl/ai_core/tbe/kernel -mindepth 2 -maxdepth 2 -type d 2>/dev/null | sed 's#.*/##' | grep -v ascend950 | tr '\n' ',')"
  echo "dynpy    : $(ls $N/op_impl/ai_core/tbe/*_impl/dynamic 2>/dev/null | tr '\n' ',')"
  echo "aclnn    : $(nm -D $N/op_api/lib/libcust_opapi.so 2>/dev/null | grep ' T aclnn' | sed 's/.* T //' | sed 's/GetWorkspaceSize//' | sort -u | tr '\n' ',')"
  echo "protoHdr : $(ls $N/op_proto/inc 2>/dev/null | tr '\n' ',')"
  echo "ascendc  : $(ls $N/op_impl/ai_core/tbe/*_impl/ascendc 2>/dev/null | tr '\n' ',')"
  echo "runSize  : $(du -h $ROOT/pkgs/${OP}_selfonly.run | cut -f1)"
} | tee $ROOT/logs/$OP.selfonly.audit.txt
echo "OK $OP $(date +%H:%M:%S)"
