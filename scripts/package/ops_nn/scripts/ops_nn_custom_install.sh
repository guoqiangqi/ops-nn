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

createsoftlink() {
    _src_path="$1"
    _dst_path="$2"
    if [ -L "$2" ]; then
        logandprint "[WARNING]: Soft link for ops is existed. Cannot create new soft link."
        return 0
    fi
    ln -s "${_src_path}" "${_dst_path}" 2> /dev/null
    if [ "$?" != "0" ]; then
        return 1
    else
        return 0
    fi
}

create_ops_nn_opp_link() {
    opp_path="$1"
    link_to_file="$2"
    ops_path="$3"
    link_from_file="$4"
    logandprint "[INFO]: create_ops_nn_opp_link ${opp_path} ${link_to_file} ${ops_path} ${link_from_file}"
    if [ ! -d "${opp_path}" ]; then
        mkdir -p "${opp_path}"
    fi
    chmod u+w "${opp_path}" 2> /dev/null

    if [ -f ${opp_path}/${link_to_file} ] || [ -L ${opp_path}/${link_to_file} ]; then
        rm -rf ${opp_path}/${link_to_file}
    fi
    createrelativelysoftlink "${ops_path}""/""${link_from_file}" "${opp_path}""/""${link_to_file}"
    logwitherrorlevel "$?" "warn" "[WARNING]: Create soft link for "${opp_path}""/""${link_to_file}". That may \
    cause some issues."
}

install_ops_nn_opp_file() {
    opp_path="$1"
    cp_file="$2"
    ops_path="$3"
    dir=$(dirname "$opp_path")
    if [ -d "${dir}" ]; then
        original_perms=$(stat -c "%a" "$dir")
        chmod u+w "${dir}" 2> /dev/null
    fi

    if [ ! -d "${opp_path}" ]; then   
        mkdir -p "${opp_path}"
    fi

    chmod u+w "${opp_path}" 2> /dev/null
    logandprint "[INFO]: install ("${ops_path}""/""${cp_file}") to ("${opp_path}""/")."
    cp -f ${ops_path}/${cp_file} ${opp_path}/
    logwitherrorlevel "$?" "error" "[ERROR]: Copy ("${ops_path}""/""${cp_file}") to ("${opp_path}""/") failed."
    if [ -n "${original_perms}" ]; then
        chmod "${original_perms}" "$dir"
    fi
}

create_ops_nn_opp_link_list() {
    opp_path="$1"
    ops_path="$2"
    logandprint "[INFO]: create_ops_nn_opp_link_list ${opp_path} ${ops_path}"
    if [ ! -d "${opp_path}" ]; then
        mkdir -p "${opp_path}"
    fi
    chmod u+w "${opp_path}" 2> /dev/null

    for file in "$ops_path"/*; do
        filename=$(basename "$file")
        createrelativelysoftlink "$file" "$opp_path/$filename"
        logwitherrorlevel "$?" "warn" "[WARNING]: Create soft link for ("${opp_path}""/""${filename}"). That may \
    cause some issues."
    done
}


get_version_dir "ops_nn_version_dir" "$install_path/$version_dir/ops_nn/version.info"

if [ -n "$ops_nn_version_dir" ]; then
    logandprint "[INFO]: Start create latest ops_nn."
    opp_path=$install_path/latest
    ops_path=$install_path/$version_dir
    create_ops_nn_opp_link ${opp_path} "ops_nn" ${ops_path} "ops_nn"

    opp_aic_info_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b
    ops_aic_info_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/config/ascend910b
    create_ops_nn_opp_link ${opp_aic_info_path} "aic-ascend910b-ops-info-nn.json" ${ops_aic_info_path} "aic-ascend910b-ops-info-nn.json"

    opp_impl_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl
    ops_impl_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe
    create_ops_nn_opp_link ${opp_impl_path} "ops_nn" ${ops_impl_path} "impl"

    opp_dynamic_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic
    ops_dynamic_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/impl/dynamic
    create_ops_nn_opp_link_list ${opp_dynamic_path} ${ops_dynamic_path}

    opp_ascendc_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/impl/ascendc
    ops_ascendc_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/impl/ascendc
    create_ops_nn_opp_link_list ${opp_ascendc_path} ${ops_ascendc_path}

    opp_kernel_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b
    ops_kernel_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/kernel
    create_ops_nn_opp_link ${opp_kernel_path} "ops_nn" ${ops_kernel_path} "ascend910b"
    create_ops_nn_opp_link_list ${opp_kernel_path} "${ops_kernel_path}/ascend910b"

    opp_config_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b
    ops_config_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/kernel/config
    create_ops_nn_opp_link ${opp_config_path} "ops_nn" ${ops_config_path} "ascend910b"
    create_ops_nn_opp_link_list ${opp_config_path} "${ops_config_path}/ascend910b"

    opp_host_path=$install_path/latest/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64
    ops_host_path=$install_path/latest/ops_nn/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64
    create_ops_nn_opp_link ${opp_host_path} "libophost_nn.so" ${ops_host_path} "libophost_nn.so"
    
    opp_graph_inc_path=$install_path/latest/opp/built-in/op_graph/inc
    ops_graph_inc_path=$install_path/latest/ops_nn/built-in/op_graph/inc
    create_ops_nn_opp_link ${opp_graph_inc_path} "nn_ops.h" ${ops_graph_inc_path} "nn_ops.h"

    opp_api_inc_path=$install_path/latest/x86_64-linux/include/aclnnop
    ops_api_inc_path=$curpath/../built-in/op_api/include/aclnnop
    install_ops_nn_opp_file ${opp_api_inc_path} "*" ${ops_api_inc_path}

    opp_api_lib_path=$install_path/latest/x86_64-linux/lib64
    ops_api_lib_path=$curpath/../built-in/op_api/lib64/x86_64
    install_ops_nn_opp_file ${opp_api_lib_path} "libopapi_nn.so" ${ops_api_lib_path}
    

    logandprint "[INFO]:Create latest ops_nn successfully."
fi
