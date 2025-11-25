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

create_ops_nn_opp_link() {
    opp_path="$1"
    link_to_file="$2"
    ops_path="$3"
    link_from_file="$4"
    if [ ! -d "${opp_path}" ]; then
        mkdir -p "${opp_path}" || { echo "Failed to create directory $opp_path" >&2; return 1;}
    fi

    if [ -f ${opp_path}/${link_to_file} ] || [ -L ${opp_path}/${link_to_file} ] || [ -d ${opp_path}/${link_to_file} ]; then
        rm -rf ${opp_path}/${link_to_file}
    fi
    if [ -f ${ops_path}/${link_from_file} ] || [ -d ${ops_path}/${link_from_file} ]; then
        createrelativelysoftlink "${ops_path}""/""${link_from_file}" "${opp_path}""/""${link_to_file}"
        logwitherrorlevel "$?" "warn" "[WARNING]: Create soft link list for "${opp_path}""/""${link_to_file}"."
    fi
}

create_ops_nn_opp_link_list() {
    opp_path="$1"
    ops_path="$2"
    if [ ! -d "${opp_path}" ]; then
        mkdir -p "${opp_path}"
    fi
    if [ ! -f "${ops_path}" ] && [ ! -d "${ops_path}" ]; then
        return
    fi
    for file in $(find "$ops_path" -maxdepth 1 | grep -v "$ops_path$"); do
        filename=$(basename "$file")
        if [ -f ${opp_path}/${filename} ] || [ -L ${opp_path}/${filename} ] || [ -d ${opp_path}/${filename} ]; then
            if [ "$filename" == "binary_info_config.json" ]; then
                local binary_json_mode=$(stat -c %a ${opp_path}/${filename})
                if [ "$(id -u)" != 0 ] && [ ! -w "${opp_path}/${filename}" ]; then
                    chmod u+w "${opp_path}/${filename}" 2>/dev/null
                fi
                python3 ${curpath}/merge_binary_info_config.py --base-file ${opp_path}/${filename} \
                    --update-file ${file} --output-file ${opp_path}/${filename}

                chmod ${binary_json_mode} ${opp_path}/${filename} 2>/dev/null
                continue
            fi
            rm -rf ${opp_path}/${filename}
        fi

        createrelativelysoftlink "$file" "$opp_path/$filename"
        logwitherrorlevel "$?" "warn" "[WARNING]: Create soft link list for ("${opp_path}""/""${filename}"). "
    done
}

link_dir_sub_dirs_files()
{
    local src_dir="$1"
    local dst_dir="$2"
    if [ ! -d "${src_dir}" ]; then
        return 0
    fi

    local revertPermission=0
    if [ "$(id -u)" != 0 ] && [ ! -w "${dst_dir}" ]; then
        chmod u+w "${dst_dir}" 2>/dev/null
        revertPermission=1
    fi

    for sub_item in $(ls ${src_dir}); do
        if [ "$src_dir/$sub_item" == "$dst_dir" ];
        then
           continue
        fi
        createrelativelysoftlink "$src_dir/$sub_item" "$dst_dir/$sub_item"
        logwitherrorlevel "$?" "warn" "[WARNING]: Create soft link list for ("${src_dir}""/""${sub_item}"). "
    done

    if [ $revertPermission -eq 1 ]; then
       chmod u-w "${dst_dir}" 2>/dev/null
    fi
}

get_version_dir "ops_nn_version_dir" "$install_path/$version_dir/ops_nn/version.info"

opp_dir=$install_path/$version_dir/opp
link_dir_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc $opp_dir/built-in/op_impl/ai_core/tbe/impl/ascendc
link_dir_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic $opp_dir/built-in/op_impl/ai_core/tbe/impl/dynamic

link_dir_sub_dirs_files $opp_dir/include/aclnnop/ops_nn $opp_dir/include/aclnnop/ops_nn/level2
link_dir_sub_dirs_files $opp_dir/include/aclnnop/ops_nn $opp_dir/include/aclnnop/
link_dir_sub_dirs_files $opp_dir/include/aclnnop/ops_nn/level2 $opp_dir/include/aclnnop/level2
rm -f $opp_dir/include/aclnnop/level2/level2

if [ -n "$ops_nn_version_dir" ]; then
    logandprint "[INFO]: Start create latest ops_nn."
    opp_original_perms="555"
    arch_original_perms="555"
    opp_dst_dir=$install_path/latest/opp
    ops_nn_dst_dir=$install_path/latest/ops_nn
    arch_dst_dir=$install_path/latest/${architectureDir}

    if [ -d "${opp_dst_dir}" ]; then
        opp_original_perms=$(stat -c "%a" "$opp_dst_dir")
        chmod -R 770 ${opp_dst_dir} 2> /dev/null
    fi

    if [ -d "${arch_dst_dir}" ]; then
        arch_original_perms=$(stat -c "%a" "$arch_dst_dir")
        chmod -R 770 ${arch_dst_dir} 2> /dev/null
    fi

    create_ops_nn_opp_link $install_path/latest "ops_nn" $install_path/$version_dir "ops_nn"

    PATTERN="ascend*"
    src_aic_info_path=$opp_dir/built-in/op_impl/ai_core/tbe/config
    dst_aic_info_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/config
    files=( $src_aic_info_path/$PATTERN )
    for file_path in "${files[@]}"; do
        soc_name=$(basename "$file_path")
        json_file="aic-${soc_name}-ops-info-nn.json"
        create_ops_nn_opp_link ${dst_aic_info_path}/${soc_name} $json_file ${src_aic_info_path}/${soc_name} $json_file
    done

    link_dir_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc $install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/ascendc
    link_dir_sub_dirs_files $opp_dir/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic $install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic

    src_kernel_path=$opp_dir/built-in/op_impl/ai_core/tbe/kernel
    dst_kernel_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel
    files=( $ops_kernel_path/$PATTERN )
    for file_path in "${files[@]}"; do
        soc_name=$(basename "$file_path")
        create_ops_nn_opp_link ${dst_kernel_path}/${soc_name} "ops_nn" ${src_kernel_path} "$soc_name"
        link_dir_sub_dirs_files ${src_kernel_path}/${soc_name}/ops_nn "${dst_kernel_path}/${soc_name}"
    done

    src_config_path=$opp_dir/built-in/op_impl/ai_core/tbe/kernel/config
    dst_config_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config
    files=( $src_config_path/$PATTERN )
    for file_path in "${files[@]}"; do
        soc_name=$(basename "$file_path")
        create_ops_nn_opp_link ${dst_config_path}/${soc_name} "ops_nn" ${src_config_path} "$soc_name"
        link_dir_sub_dirs_files ${src_config_path}/${soc_name}/ops_nn "${dst_config_path}/${soc_name}"
    done

    src_host_path=$opp_dir/built-in/op_impl/ai_core/tbe/op_host/lib/linux/${architecture}
    dst_host_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/${architecture}
    create_ops_nn_opp_link ${dst_host_path} "libophost_nn.so" ${src_host_path} "libophost_nn.so"

    src_graph_inc_path=$opp_dir/built-in/op_graph/inc
    dst_graph_inc_path=$install_path/latest/opp/built-in/op_graph/inc
    create_ops_nn_opp_link ${dst_graph_inc_path} "nn_ops.h" ${src_graph_inc_path} "nn_ops.h"

    link_dir_sub_dirs_files $opp_dir/include/aclnnop/ops_nn $install_path/latest/include/aclnnop/
    link_dir_sub_dirs_files $opp_dir/include/aclnnop/ops_nn/level2 $install_path/latest/include/aclnnop/level2
    rm -f $install_path/latest/include/aclnnop/level2/level2

    create_ops_nn_opp_link $install_path/latest/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/${architecture} "libopapi_nn.so" $opp_dir/built-in/op_impl/ai_core/tbe/op_api/lib/linux/${architecture} "libopapi_nn.so"
    create_ops_nn_opp_link $install_path/latest/opp/lib64/ "libopapi_nn.so" $opp_dir/lib64/ "libopapi_nn.so"
    create_ops_nn_opp_link $install_path/latest/${architectureDir}/lib64/ "libopapi_nn.so" $opp_dir/lib64/ "libopapi_nn.so"

    chmod "${opp_original_perms}" "$opp_dst_dir"
    chmod "${arch_original_perms}" "$arch_dst_dir"
    logandprint "[INFO]:Create latest ops_nn successfully."
fi