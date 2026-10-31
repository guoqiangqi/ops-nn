#!/bin/bash
# Isolated candidate build/install. Run serially in the dedicated A2 checkout.
set -euo pipefail
TAG=${1:?candidate tag}
ALGORITHM=${2:?0 tree / 1 table / 2 resident / 3 streaming}
TASK_ROOT=${USM_BUILD_ROOT:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_build}
RESULT_ROOT=${USM_RESULTS:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_results}
INSTALL_BASE=${USM_INSTALL_BASE:-/home/chenlinxin/fzy/union_sparse_meta_a2a3_install}
TARGET_ROOT="$RESULT_ROOT/installs/$TAG"
mkdir -p "$RESULT_ROOT/$TAG" "$RESULT_ROOT/installs"
cd "$TASK_ROOT"
KERNEL=experimental/index/union_sparse_meta/op_kernel/arch22/union_sparse_meta_simd.h
cp "$KERNEL" "$RESULT_ROOT/$TAG/kernel.default.h"
trap 'cp "$RESULT_ROOT/$TAG/kernel.default.h" "$KERNEL"' EXIT
python3 - "$KERNEL" "$ALGORITHM" <<'PY'
from pathlib import Path
import re,sys
p=Path(sys.argv[1]); text=p.read_text()
text,n=re.subn(r'#define UNION_SPARSE_META_SIMD_ALGORITHM \d+',
    '#define UNION_SPARSE_META_SIMD_ALGORITHM '+sys.argv[2],text)
assert n==1
p.write_text(text)
PY
cp "$KERNEL" "$RESULT_ROOT/$TAG/kernel.h"
git diff HEAD -- experimental/index/union_sparse_meta > "$RESULT_ROOT/$TAG/source.diff"
tar -czf "$RESULT_ROOT/$TAG/operator_source.tgz" experimental/index/union_sparse_meta
timeout 600 bash build.sh --opkernel --experimental --ops=union_sparse_meta \
    --soc=ascend910b --vendor_name=custom_nn -j40 > "$RESULT_ROOT/$TAG/build.log" 2>&1
cp -a "$INSTALL_BASE" "$TARGET_ROOT"
VENDOR="$TARGET_ROOT/vendors/custom_nn_nn"
cp build/binary/ascend910b/bin/ascend910b/union_sparse_meta/* "$VENDOR/op_impl/ai_core/tbe/kernel/ascend910b/union_sparse_meta/"
cp build/binary/ascend910b/bin/config/ascend910b/union_sparse_meta.json "$VENDOR/op_impl/ai_core/tbe/kernel/config/ascend910b/"
cp build/libophost_nn.so "$VENDOR/op_impl/ai_core/tbe/op_tiling/liboptiling.so"
cp -a experimental/index/union_sparse_meta/op_kernel/. "$VENDOR/op_impl/ai_core/tbe/custom_nn_nn_impl/ascendc/union_sparse_meta/"
sha256sum "$VENDOR/op_impl/ai_core/tbe/kernel/ascend910b/union_sparse_meta/"* \
    "$VENDOR/op_impl/ai_core/tbe/op_tiling/liboptiling.so" "$RESULT_ROOT/$TAG/kernel.h" \
    > "$RESULT_ROOT/$TAG/SHA256SUMS"
git rev-parse HEAD > "$RESULT_ROOT/$TAG/base_commit.txt"
echo "BUILT $TAG $TARGET_ROOT"
