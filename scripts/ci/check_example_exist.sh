#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

# 检查PR涉及的算子是否都有example，没有则失败：
#   1. 从cmake/variables.cmake提取算子类别清单
#   2. 从pr_file（变更文件列表，每行一个路径）中提取涉及的算子目录（路径形如 <category>/<op>/...），
#      跳过 .md 文件、测试文件以及experimental算子（experimental由check_experimental_example.sh单独处理）
#   3. 有def配置（op_host/*_def*.cpp）的算子若不存在examples/test_aclnn_*文件，则报错退出1；
#      没有def配置的算子不需要example
#   返回值：0表示通过（含PR未涉及算子的场景），1表示存在缺少example的算子

current_dir=$(cd "$(dirname "$0")/../.." && pwd)
variables_cmake="cmake/variables.cmake"
pr_file=$(realpath "${1:-pr_filelist.txt}")

if [ ! -f "$current_dir/$variables_cmake" ]; then
    echo "[ERROR] $current_dir/$variables_cmake not found"
    exit 1
fi
if [ ! -f "$pr_file" ]; then
    echo "[ERROR] pr_file not found: $pr_file"
    exit 1
fi

op_category_list=$(grep -oP 'set\(OP_CATEGORY_LIST\s*\K".*"' $current_dir/$variables_cmake | sed 's/"//g')
IFS=' ' read -r -a op_categories <<< "$op_category_list"
# 算子标记目录：算子路径剩余部分（去掉<category>/<op>/后）含这些目录的才认为是算子代码变更，用于排除common等公共目录
marker_re='(op_host|op_kernel_aicpu|op_kernel|op_api|op_graph|op_tiling|op_proto|framework)/'

# 提取PR涉及的算子，去重保存到touched_ops
declare -A touched_ops=()
mapfile -t lines < "${pr_file}"
for file_path in "${lines[@]}"
do
    # 去除前后空格
    file_path=$(echo "$file_path" | xargs)
    # 跳过空行
    if [ -z "$file_path" ]; then
        continue
    fi
    # 跳过 .md 后缀的文件 和 测试文件 以及experimental算子
    if [[ "$file_path" == *.md || "$file_path" == */tests/* || "$file_path" == *"experimental"* ]]; then
        continue
    fi
    op=""
    for category in "${op_categories[@]}"
    do
        if [[ "$file_path" =~ (^|/)${category}/([^/]+)/(.*)$ ]]; then
            op=${BASH_REMATCH[2]}
            rest=${BASH_REMATCH[3]}
            break
        fi
    done
    [ -z "$op" ] && continue
    # 跳过公共目录
    if [[ "$op" == "common" ]]; then
        continue
    fi
    # 路径中不含算子标记目录的，认为不是算子代码变更
    if ! [[ "$rest" =~ $marker_re ]]; then
        continue
    fi
    touched_ops["$op"]=1
done

if [ ${#touched_ops[@]} -eq 0 ]; then
    echo "[INFO] no operator involved in this PR, skip example check"
    exit 0
fi

# 逐个检查涉及算子：有def配置的算子必须存在examples/test_aclnn_*文件，没有def配置的不检查
missing_ops=()
for op in "${!touched_ops[@]}"
do
    op_dir=""
    for category in "${op_categories[@]}"
    do
        if [ -d "$current_dir/$category/$op" ]; then
            op_dir="$current_dir/$category/$op"
            break
        fi
    done
    # 找不到算子目录的跳过（目录已删除等场景）
    if [ -z "$op_dir" ]; then
        continue
    fi
    # 没有def配置的算子不需要example
    if ! ls "$op_dir"/op_host/*_def*.cpp 1> /dev/null 2> /dev/null; then
        continue
    fi
    if ! ls "$op_dir"/examples/test_aclnn_* 1> /dev/null 2> /dev/null; then
        missing_ops+=("$op")
    fi
done

if [ ${#missing_ops[@]} -ne 0 ]; then
    echo "[ERROR] the following ops involved in this PR do not have examples:"
    for op in "${missing_ops[@]}"
    do
        echo "[ERROR]   op:$op has no examples/test_aclnn_* files"
    done
    echo "[ERROR] please add examples for these ops, refer to scripts/opgen/template/add_example"
    exit 1
fi

echo "==================================="
echo "All involved ops have examples!"
echo "==================================="
exit 0
