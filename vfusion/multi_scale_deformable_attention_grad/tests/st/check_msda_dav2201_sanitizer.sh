#!/usr/bin/env bash
# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# 在真机上运行四种设备检查。第二个参数指定保存日志的目录。
set -euo pipefail

cann=${ASCEND_HOME_PATH:?请先加载 CANN 开发环境}
here=$(cd "$(dirname "$0")" && pwd)
kernel_dir=$(cd "$here/../../op_kernel" && pwd)
device=${1:-0}
logs=${2:-$(mktemp -d)}
mkdir -p "$logs"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

"$cann/bin/bisheng" -x asc --npu-arch=dav-2201 --cce-auto-sync=off --cce-enable-sanitizer -g \
    -O2 -std=c++17 -fPIC -c "$kernel_dir/msda_dav2201.asc" -o "$build/msda.o"
g++ -std=c++17 -O2 -g -I"$cann/include" -I"$kernel_dir" "$here/msda_dav2201_sanitizer.cpp" "$build/msda.o" \
    -L"$cann/lib64" -lascendcl -lascendc_runtime -lruntime -lascendalog -lunified_dlog -lprofapi -lmmpa -lc_sec \
    -o "$build/check"
for mode in memcheck racecheck initcheck synccheck; do
    report="$logs/$mode.log"
    mssanitizer -t "$mode" --cache-size 64 -- "$build/check" "$device" > "$report" 2>&1
    # 工具发现设备错误时也可能返回零，逐次核对全部前反向启动。
    if grep -Eq '====== (ERROR|WARNING):' "$report" || ! grep -q '所有设备检查用例已执行完成' "$report" \
        || [[ $(grep -c 'No error detected' "$report") != 117 ]]; then
        echo "设备检查未通过，请查看 $report" >&2
        exit 1
    fi
    echo "$mode 已核对 117 次内核启动，日志保存在 $report"
done
