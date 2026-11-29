#!/usr/bin/env bash
# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# 以独立的 CANN 算子库构建，保留工具包自带的实现供对照。
set -euo pipefail
cann=${ASCEND_HOME_PATH:?请先加载 CANN 环境}
grad_dir=$(cd "$(dirname "$0")" && pwd)
forward_dir="$grad_dir/../multi_scale_deformable_attn_function"
repo_dir=$(cd "$grad_dir/../.." && pwd)
target=${1:-"$cann/opp/vendors/msda/op_api/lib"}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-O2 -fPIC -std=c++17 -DCANN_MSDA_DAV2201 -D_GLIBCXX_USE_CXX11_ABI=0
    -I"$repo_dir/common/inc" -I"$repo_dir/common/stub/op_api" -I"$cann/include" -I"$cann/include/aclnn" -I"$cann/include/aclnnop"
    -I"$cann/include/aclnnop/level2" -I"$cann/pkg_inc" -I"$cann/include/experiment")
for base in "$forward_dir" "$grad_dir"; do
    for source in "$base"/op_api/*.cpp; do
        g++ "${flags[@]}" -c "$source" -o "$work/$(basename "$source").o"
    done
done
"$cann/bin/bisheng" -x asc --npu-arch=dav-2201 --cce-auto-sync=off -O2 -std=c++17 -fPIC -c \
    "$grad_dir/op_kernel/msda_dav2201.asc" -o "$work/msda.o"
g++ -shared -Wl,-Bsymbolic-functions,-z,defs -o "$work/libmsda_opapi.so" "$work"/*.o \
    -L"$cann/lib64" -lopapi_math -lnnopbase -lascendcl -lascendc_runtime -lruntime -lmetadef -lplatform -lmmpa -lunified_dlog -lascendalog -lc_sec -lprofapi
mkdir -p "$target"
install -m 755 "$work/libmsda_opapi.so" "$target/.libmsda_opapi.so.$$"
mv "$target/.libmsda_opapi.so.$$" "$target/libmsda_opapi.so"
echo "已安装 MSDA 算子库到 $target/libmsda_opapi.so"
