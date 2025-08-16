#!/bin/bash
# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# bash build_binary_single_op_exe_task.sh {opc_cmd_file} {out_cmd_file} {compile_thread_num}(optional, default=1)
set -e
SCRIPT_NAME_OF_GEN_OPCINFO="gen_opcinfo_for_socversion.sh"
COMMON_BINARY_CONCIG_NAME="binary_config.csv"
IMPL_FILE_NAME="all_ops_impl_mode.ini"

main() {
  echo "[INFO]excute file: $0"
  if [ $# -lt 1 ]; then
    echo "[ERROR]input error"
    echo "[ERROR]bash $0 {task_path} {compile_thread_num}(optional, default=1)"

    exit 1
  fi
  task_path=$1
  if [ $# -gt 1 ]; then
    compile_thread_num=$2
  else
    echo "[INFO]will set compile_thread_num = 1, use default value"
    compile_thread_num=1
  fi
  if [ ${compile_thread_num} -lt 1 ]; then
    echo "[INFO]will set compile_thread_num = 1, the compile_thread_num < 1"
    compile_thread_num=1
  fi
  OUTPUT_PATH="$3"
  mkdir -p $OUTPUT_PATH/build_logs/

  source build_env.sh
  opc_cmd_file="${task_path}/${opc_task_name}"
  out_cmd_file="${task_path}/${out_task_name}"
  echo "[INFO]exe_task: opc_cmd_file = ${opc_cmd_file}"
  echo "[INFO]exe_task: out_cmd_file = ${out_cmd_file}"
  echo "[INFO]exe_task: compile_thread_num = ${compile_thread_num}"

  CURRENT_DIR=$(dirname $(readlink -f ${BASH_SOURCE[0]}))
  TOP_DIR=$(cd ${CURRENT_DIR}/../..;pwd)
  OP_CACHE_DIR=${TOP_DIR}/vendor/hisi/build/scripts/op_cache
  if [ -d "${OP_CACHE_DIR}" ] && [ "${OP_CACHE_ENABLE}" == "true" ];then  # not exist
    exist_op_cache=true
    python3 ${OP_CACHE_DIR}/op_make_hash.py make_public_hash
  fi

  # step1: do compile kernel with compile_thread_num
  [ -e /tmp/binary_exe_task ] || mkfifo /tmp/binary_exe_task
  exec 8<>/tmp/binary_exe_task   # 创建文件描述符8
  rm -rf /tmp/binary_exe_task
  for ((i=1;i<=${compile_thread_num};i++))
  do
    echo >&8
  done

  opc_list_num=$(cat ${opc_cmd_file} |wc -l)
  random_opc_nums=$(shuf -i  1-${opc_list_num})
  for i in ${random_opc_nums}
  do
  read -u8
  {
    set +e
    cmd_task=$(sed -n ''${i}'p;' ${opc_cmd_file})
    key=$(echo "${cmd_task}" | grep -oP '\w*\.json_\d*')
    echo "[INFO]exe_task: begin to build kernel with cmd: ${cmd_task}."
    start_time=$(date +%s)
    # avoid the opc processe from hanging

    if [ "${exist_op_cache}" == "true" ];then
      echo "python3 ${OP_CACHE_DIR}/op_cache.py -- ${cmd_task}" > "${OUTPUT_PATH}/build_logs/${key}.log"
      python3 ${OP_CACHE_DIR}/op_cache.py -- ${cmd_task} >> "${OUTPUT_PATH}/build_logs/${key}.log" 2>&1
    else
      echo ${cmd_task} > "${OUTPUT_PATH}/build_logs/${key}.log"
      timeout 7200 ${cmd_task} >> "${OUTPUT_PATH}/build_logs/${key}.log" 2>&1
    fi
    
    end_time=$(date +%s)
    exe_time=$((end_time-start_time))
    echo "[INFO]exe_task: end to build kernel with cmd: ${cmd_task} --exe_time=${exe_time}"
    echo >&8
  }&
  done
  wait  # 等待所有的算子编译结束

  # step2: gen output one by one
  cat ${out_cmd_file} | while read cmd_task
  do
    echo "[INFO]exe_task: begin to gen kernel list with cmd: ${cmd_task}."
    ${cmd_task}
  done
}
set -o pipefail
main "$@"|gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
