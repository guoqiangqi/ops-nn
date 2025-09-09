#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
curpath=$(dirname $(readlink -f "$0"))
SCENE_FILE="${curpath}""/../scene.info"
OPP_COMMON="${curpath}""/opp_common.sh"
common_func_path="${curpath}/common_func.inc"
. "${OPP_COMMON}"
. "${common_func_path}"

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

remove_empty_file() {
    target_dir="$1"
    if [ -d "$target_dir" ] && [ -z "$(ls -A $target_dir)" ]; then
        dir="$target_dir"
        while [ -n "$dir" ] && [ "$dir" != "/" ]; do
            if [ -z "$(ls -A "$dir")" ]; then    
                rmdir "$dir"
            else   
                break   
            fi
            dir=$(dirname "$dir")
            if [[ $dir == $install_path/latest ]]; then
                return 0
            fi
        done
    fi
}

remove_ops_nn_opp_file() {
    opp_path="$1"
    opp_file="$2"
    chmod u+w "${opp_path}" 2> /dev/null
    opp_link_file=${opp_path}/${opp_file}
    if [ -f "${opp_link_file}" ] || [ -L "${opp_link_file}" ]; then
        logandprint "[INFO]: Delete the latest ops_nn file ("${opp_link_file}")."
        rm -rf "${opp_link_file}"
        logwitherrorlevel "$?" "warn" "[WARNING]Delete the latest ops_nn file ("${opp_link_file}") failed."
    fi
    remove_empty_file ${opp_path}
}

remove_ops_nn_opp_link() {
    opp_path="$1" 
    chmod u+w "${opp_path}" 2> /dev/null
    for file in "${opp_path}"/*; do
        if [ -f "${file}" ] || [ -L "${file}" ]; then
            logandprint "[INFO]: Delete the latest ops_nn file ("${file}")."
            target_path=$(readlink -f "${file}")
            if [[ "$target_path" == *"/ops_nn/"* ]]; then
                rm -rf "${file}"
                logwitherrorlevel "$?" "warn" "[WARNING]Delete the latest ops_nn file ("${file}") failed."
            fi
        fi
    done
    remove_empty_file ${opp_path}
}

remove_ops_nn_header() {
    latest_path="$1"
    header_cfg="$2"
    if [ ! -d "$latest_path" ]; then
        logandprint "[INFO]: Delete the latest ops_nn file ("${latest_path}") not exist."
        return 0
    fi
    chmod u+w "${latest_path}" 2> /dev/null

    if [ ! -f "$header_cfg" ]; then
        logandprint "[INFO]: Delete the latest ops_nn file ("${header_cfg}") not exist."
        return 0
    fi

    awk -F';' '{for(i=1;i<=NF;i++){gsub(/^[ \t]+|[ \t]+$/, "", $i); if ($i != "") print $i}}' ${header_cfg} | while read file; do
        if [ -f "$latest_path/$file" ]; then
            rm -f "$latest_path/$file"
        fi
    done

    while IFS= read -r line; do
        IFS=';' read -ra FILENAMES <<< "$line"        
        for filename in "${FILENAMES[@]}"; do
            if [[ -f "$latest_path/$filename" ]]; then
                rm "$latest_path/$filename"
            fi
        done
    done < "$header_cfg"
    remove_empty_file ${latest_path}
}

get_version_dir "ops_nn_version_dir" "$install_path/$version_dir/ops_nn/version.info"

if [ -n "$ops_nn_version_dir" ]; then
    logandprint "[INFO]: Start remove latest ops_nn ."
    opp_path=$install_path/latest
    remove_ops_nn_opp_link ${opp_path} "ops_nn"
    opp_aic_info_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b
    remove_ops_nn_opp_link ${opp_aic_info_path} "aic-ascend910b-ops-info-nn.json"

    opp_dynamic_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic
    remove_ops_nn_opp_link ${opp_dynamic_path}

    opp_ascendc_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/ascendc
    remove_ops_nn_opp_link ${opp_ascendc_path}
    
    opp_impl_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl
    remove_ops_nn_opp_link ${opp_impl_path}

    opp_kernel_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b
    remove_ops_nn_opp_link ${opp_kernel_path}

    opp_config_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b
    remove_ops_nn_opp_link ${opp_config_path} 

    opp_host_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64
    remove_ops_nn_opp_link ${opp_host_path} "libophost_nn.so"

    opp_graph_inc_path=$install_path/latest/opp/built-in/op_graph/inc
    remove_ops_nn_opp_link ${opp_graph_inc_path} "nn_ops.h"

    opp_api_inc_path=$install_path/latest/x86_64-linux/include/aclnnop
    ops_api_header=$curpath/../built-in/op_api/aclnn_header.cfg
    remove_ops_nn_header ${opp_api_inc_path} ${ops_api_header}
        
    opp_api_lib_path=$install_path/latest/x86_64-linux/lib64
    remove_ops_nn_opp_file ${opp_api_lib_path} "libopapi_nn.so"

    logandprint "[INFO]: Remove latest ops_nn successfully."
fi
