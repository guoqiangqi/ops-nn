#!/bin/bash
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

curpath=$(dirname $(readlink -f "$0"))
SCENE_FILE="${curpath}""/../scene.info"
OPP_COMMON="${curpath}""/opp_common.sh"
common_func_path="${curpath}/common_func.inc"
. "${OPP_COMMON}"
. "${common_func_path}"
# init arch
architecture=$(uname -m)
architectureDir="${architecture}-linux"

while true; do
    case "$1" in
    --install-path=*)
        install_path=$(echo "$1" | cut -d"=" -f2-)
        shift
        ;;
    --version-dir=*)
        version_dir=$(echo "$1" | cut -d"=" -f2)
        shift
        ;;
    --latest-dir=*)
        latest_dir=$(echo "$1" | cut -d"=" -f2)
        shift
        ;;
    -*)
        shift
        ;;
    *)
        break
        ;;
    esac
done
get_version_dir "ops_nn_kernel_version_dir" "$install_path/$version_dir/ops_nn/version.info"

remove_link_sub_dirs_files()
{
    local src_dir="$(realpath $1)"
    local dst_dir="$2"
    if [ ! -d "${src_dir}" ]; then
        echo "link_dir_sub_dirs_files src_dir ${src_dir} not exists"
        return 0
    fi

    local revertPermission=0
    if [ "$(id -u)" != 0 ] && [ ! -w "${dst_dir}" ]; then
        chmod u+w "${dst_dir}" 2>/dev/null
        revertPermission=1
    fi

    for sub_item in $(ls ${dst_dir}); do
        if [ ! -L "${dst_dir}/${sub_item}" ]; then
            continue
        fi
        realpath $dst_dir/$sub_item | grep -wqE "^$src_dir"
        if [ $? -eq 0 ];
        then
            rm -f $dst_dir/$sub_item
        fi
    done

    if [ $revertPermission -eq 1 ]; then
       chmod u-w "${dst_dir}" 2>/dev/null
    fi
}

opp_dir=$install_path/$version_dir/opp
remove_link_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc $opp_dir/built-in/op_impl/ai_core/tbe/impl/ascendc
remove_link_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic $opp_dir/built-in/op_impl/ai_core/tbe/impl/dynamic
remove_link_sub_dirs_files $opp_dir/include/aclnnop/ops_nn $opp_dir/include/aclnnop
remove_link_sub_dirs_files $opp_dir/include/aclnnop/ops_nn $opp_dir/include/aclnnop/level2

PATTERN="ascend*"
kernel_path=$opp_dir/built-in/op_impl/ai_core/tbe/kernel
files=( $kernel_path/$PATTERN )
for file_path in "${files[@]}"; do
    soc_name=$(basename "$file_path")
    remove_link_sub_dirs_files ${kernel_path}/${soc_name}/ops_nn "${kernel_path}/${soc_name}"
done

config_path=$opp_dir/built-in/op_impl/ai_core/tbe/kernel/config
files=( $config_path/$PATTERN )
for file_path in "${files[@]}"; do
    soc_name=$(basename "$file_path")
    remove_link_sub_dirs_files ${config_path}/${soc_name}/ops_nn "${config_path}/${soc_name}"
done

if [ -L $install_path/latest ]; then
    remove_link_sub_dirs_files $opp_dir/include/aclnnop/ $install_path/latest/include/aclnnop/
    remove_link_sub_dirs_files $opp_dir/include/aclnnop/level2 $install_path/latest/include/aclnnop/level2

    remove_link_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc $install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/ascendc
    remove_link_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic $install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic

    rm -fr $install_path/latest/${architectureDir}/include/aclnnop/ops_nn
    rm -fr $install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config/*/ops_nn
    rm -fr $install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/*/ops_nn
fi