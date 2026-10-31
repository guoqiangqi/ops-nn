#!/bin/bash
# Isolated candidate build/install. Run serially in the dedicated A2 checkout.
set -euo pipefail
TAG=${1:?candidate tag}
ALGORITHM=${2:?0 tree / 2 resident / 3 streaming / 7 pre-stream / 15 dispatch}
INPUT_WINDOW=${3:-128}
OUTPUT_KIB=${4:-32}
BRCB128=${5:-1}
CAUSAL_RANGE=${6:-1}
REUSE_PADDING=${7:-1}
BULK_PROPOSAL_ZERO=${8:-1}
STRIDED_B1=${9:-1}
TASK_ROOT=${USM_BUILD_ROOT:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_build}
RESULT_ROOT=${USM_RESULTS:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_results}
INSTALL_BASE=${USM_INSTALL_BASE:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_install}
TARGET_ROOT="$RESULT_ROOT/installs/$TAG"
mkdir -p "$RESULT_ROOT/$TAG" "$RESULT_ROOT/installs"
cd "$TASK_ROOT"
KERNEL=experimental/index/union_sparse_meta/op_kernel/arch22/union_sparse_meta_simd.h
TILING=experimental/index/union_sparse_meta/op_host/arch22/union_sparse_meta_tiling.cpp
cp "$KERNEL" "$RESULT_ROOT/$TAG/kernel.default.h"
cp "$TILING" "$RESULT_ROOT/$TAG/tiling.default.cpp"
trap 'cp "$RESULT_ROOT/$TAG/kernel.default.h" "$KERNEL"; cp "$RESULT_ROOT/$TAG/tiling.default.cpp" "$TILING"' EXIT
python3 - "$KERNEL" "$ALGORITHM" "$TILING" "$INPUT_WINDOW" "$OUTPUT_KIB" "$BRCB128" "$CAUSAL_RANGE" "$REUSE_PADDING" "$BULK_PROPOSAL_ZERO" "$STRIDED_B1" <<'PY'
from pathlib import Path
import re,sys
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_ALGORITHM \d+',
    '#define UNION_SPARSE_META_SIMD_ALGORITHM '+sys.argv[2],text)
assert n==1
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_BRCB128 \d+',
    '#define UNION_SPARSE_META_SIMD_BRCB128 '+sys.argv[6],text)
assert n==1
p.write_text(text)
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_CAUSAL_RANGE \d+',
    '#define UNION_SPARSE_META_SIMD_CAUSAL_RANGE '+sys.argv[7],text)
assert n==1
p.write_text(text)
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_REUSE_PADDING \d+',
    '#define UNION_SPARSE_META_SIMD_REUSE_PADDING '+sys.argv[8],text)
assert n==1
p.write_text(text)
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO \d+',
    '#define UNION_SPARSE_META_SIMD_BULK_PROPOSAL_ZERO '+sys.argv[9],text)
assert n==1
p.write_text(text)
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_STRIDED_B1 \d+',
    '#define UNION_SPARSE_META_SIMD_STRIDED_B1 '+sys.argv[10],text)
assert n==1
p.write_text(text)
p=Path(sys.argv[3]); text=p.read_text()
for key,value in [('INPUT_WINDOW',sys.argv[4]),('OUTPUT_KIB',sys.argv[5])]:
    text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_'+key+r' \d+',
        '#define UNION_SPARSE_META_SIMD_'+key+' '+value,text)
    assert n==1
p.write_text(text)
PY
cp "$KERNEL" "$RESULT_ROOT/$TAG/kernel.h"
git diff HEAD -- experimental/index/union_sparse_meta > "$RESULT_ROOT/$TAG/source.diff"
tar -czf "$RESULT_ROOT/$TAG/operator_source.tgz" experimental/index/union_sparse_meta
extra_build_args=()
if [ "${USM_SANITIZER:-0}" = 1 ]; then extra_build_args+=(--mssanitizer); fi
timeout 600 bash build.sh --opkernel --experimental --ops=union_sparse_meta \
    --soc=ascend910b --vendor_name=custom_nn -j40 "${extra_build_args[@]}" > "$RESULT_ROOT/$TAG/build.log" 2>&1
cp build/CMakeCache.txt "$RESULT_ROOT/$TAG/CMakeCache.txt"
cp -a "$INSTALL_BASE" "$TARGET_ROOT"
VENDOR="$TARGET_ROOT/vendors/custom_nn_nn"
# The package-generated script embeds its original absolute installation path.
# Keep manual sourcing consistent with the explicit, asserted benchmark runner.
python3 - "$VENDOR/bin/set_env.bash" "$INSTALL_BASE" "$TARGET_ROOT" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
p.write_text(p.read_text().replace(sys.argv[2],sys.argv[3]))
PY
cp build/binary/ascend910b/bin/ascend910b/union_sparse_meta/* "$VENDOR/op_impl/ai_core/tbe/kernel/ascend910b/union_sparse_meta/"
cp build/binary/ascend910b/bin/config/ascend910b/union_sparse_meta.json "$VENDOR/op_impl/ai_core/tbe/kernel/config/ascend910b/"
cp build/libophost_nn.so "$VENDOR/op_impl/ai_core/tbe/op_tiling/liboptiling.so"
cp -a experimental/index/union_sparse_meta/op_kernel/. "$VENDOR/op_impl/ai_core/tbe/custom_nn_nn_impl/ascendc/union_sparse_meta/"
sha256sum "$VENDOR/op_impl/ai_core/tbe/kernel/ascend910b/union_sparse_meta/"* \
    "$VENDOR/op_impl/ai_core/tbe/op_tiling/liboptiling.so" "$RESULT_ROOT/$TAG/kernel.h" \
    > "$RESULT_ROOT/$TAG/SHA256SUMS"
git rev-parse HEAD > "$RESULT_ROOT/$TAG/base_commit.txt"
echo "BUILT $TAG $TARGET_ROOT"
