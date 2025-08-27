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

THREAD_CFG="build_thread_config.env"

function get_simplified_key_mode() {
    if [ $# -ne 5 ]; then
        echo "错误：函数需要5个参数，实际提供了$#个" >&2
        return 1
    fi
    local workdir="$1"
    local op_type="$2"
    local op_file_name="$3"
    local soc_version_lower="$4"
    local simplified_key_config_file="$5"

    # 检查并处理以 "_apt" 结尾的 op_file_name
    if [[ "$op_file_name" == *_apt ]]; then
        echo "提示: 操作文件名 '$op_file_name' 以 '_apt' 结尾，将删除后缀" >&2
        op_file_name="${op_file_name%_apt}"  # 删除 "_apt" 后缀
        echo "处理后的操作文件名: '$op_file_name'" >&2
    fi

    # 优先级1： 搜索build/tbe/config路径，后缀simplified_key.ini
    source build_env.sh
    local search_pattern="${binary_config_dir}/${soc_version_lower}/${op_file_name}/${op_file_name}_simplified_key.ini"
    local matching_files=( $(echo $search_pattern) )
    # 检查是否找到文件
    if [ -f "${matching_files[0]}" ]; then
        echo "${matching_files[0]}"
        return 0
    fi
    # 优先级2： 搜索math/{op_file_name}/op_host/config路径，后缀simplified_key.ini
    local search_pattern2="${workdir}/../../math/${op_file_name}/op_host/config/${soc_version_lower}/${op_file_name}_simplified_key.ini"
    local matching_files2=( $(echo $search_pattern2) )
    # 检查是否找到文件
    if [ -f "${matching_files2[0]}" ]; then
        echo "${matching_files2[0]}"
        return 0
    else
        echo "${simplified_key_config_file}"
        return 1
    fi
}

function get_binary_config_path() {
    if [ $# -ne 5 ]; then
        echo "错误：函数需要5个参数，实际提供了$#个" >&2
        return 1
    fi
    local workdir="$1"
    local soc_version_lower="$2"
    local op_type="$3"
    local op_file_name="$4"
    local binary_config_file="$5"

    # 检查并处理以 "_apt" 结尾的 op_file_name
    if [[ "$op_file_name" == *_apt ]]; then
        echo "提示: 操作文件名 '$op_file_name' 以 '_apt' 结尾，将删除后缀" >&2
        op_file_name="${op_file_name%_apt}"  # 删除 "_apt" 后缀
        echo "处理后的操作文件名: '$op_file_name'" >&2
    fi

    # 优先级1：build/tbe/config路径下，带_binary后缀
    source build_env.sh
    local primary_pattern="${binary_config_dir}/${soc_version_lower}/${op_file_name}/${op_file_name}_binary.json"
    local primary_files=( $(echo $primary_pattern) )
    if [ -f "${primary_files[0]}" ]; then
        echo "${primary_files[0]}"
        return 0
    fi
    # 优先级2：math/{op_file_name}/op_host/config路径下，带_binary后缀
    local fallback_path="${workdir}/../../math/${op_file_name}/op_host/config/${soc_version_lower}/${op_file_name}_binary.json"
    if [ -f "${fallback_path}" ]; then
        echo "${fallback_path}"
        return 0
    else
        echo "${binary_config_file}"
        return 1
    fi
}

function get_thread_num() {
  local _thread_num=1
  local _op_type=$1
  _thread_num=$(awk -F '=' '/'^${_op_type}='/{print $2;exit}' ${THREAD_CFG})
  if [ "${_thread_num}" == "" ];then
     return 1
  fi
  return ${_thread_num}
}

function get_thread_num_with_json_config() {
  local _thread_num=1
  local _binary_config_full_path=$1
  _thread_num=$(cat ${_binary_config_full_path} | grep bin_filename | wc -l)
  if [ "${_thread_num}" == "" ];then
     return 1
  fi
  return ${_thread_num}
}
