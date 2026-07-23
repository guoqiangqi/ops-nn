#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: $(basename "$0") <file_path1> [file_path2] ..."
    exit 1
fi
root=$(
    cd "$(dirname $0)"
    cd ../../build/static_library_files/lib64
    pwd
)

# 收集所有文件，按 CMakeFiles 前后的目录分组
declare -A GROUP_DIRS

for filepath in "$@"; do
    # 检查路径是否包含 CMakeFiles
    if [[ ! "$filepath" == *"/CMakeFiles/"* ]]; then
        echo "Warning: skipping non-CMakeFiles path: $filepath" >&2
        continue
    fi

    # 截取 CMakeFiles 前后两段
    prefix="${filepath%%CMakeFiles*}"        # CMakeFiles 之前的部分
    suffix="${filepath#*CMakeFiles/}"        # CMakeFiles 之后的部分

    # 取 suffix 的第一级目录名（即 target_name.dir）
    target_dir="${suffix%%/*}"
    o_file="${suffix#*/}"

    
    # 完整的目标目录
    target_path="${prefix}CMakeFiles/${target_dir}"
    if [[ ! ${GROUP_DIRS[$target_path]+x} ]];then
        GROUP_DIRS["$target_path"]=$o_file
    else
        GROUP_DIRS["$target_path"]+=" $o_file"
    fi
done

if [[ ${#GROUP_DIRS[@]} -eq 0 ]]; then
    echo "Error: no valid CMakeFiles paths found" >&2
    exit 1
fi

# 对每个分组目录执行打包
for dir in "${!GROUP_DIRS[@]}"; do
    if [[ ! -d "$dir" ]]; then
        echo "Warning: directory not found: $dir" >&2
        continue
    fi

    echo "=== Archiving: $dir ==="

    pushd "$dir" > /dev/null

    # 收集所有 .o 文件
    o_files=(${GROUP_DIRS[$dir]})

    if [[ ! -f "${o_files[0]:-}" ]]; then
        echo "  Warning: no .o files found in $dir" >&2
        popd > /dev/null
        continue
    fi

    echo "  Files: ${#o_files[@]}"
    ar qcsP $root/libcann_nn_static.a "${o_files[@]}"

    echo "  Output: ${dir}/libcann_nn_static.a"

    popd > /dev/null
done

echo "=== Done ==="
