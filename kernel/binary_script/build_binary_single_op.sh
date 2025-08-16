#!/bin/bash
# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# bash build_binary_single_op.sh {op_type} {soc_version} {output_path} {opc_info_csv}(optional)
SCRIPT_NAME_OF_GEN_OPCINFO="gen_opcinfo_for_socversion.sh"
COMMON_BINARY_CONCIG_NAME="binary_config.csv"
IMPL_FILE_NAME="all_ops_impl_mode.ini"

source get_threadnum_with_op.sh

main() {
  echo "[INFO]excute file: $0"
  if [ $# -lt 3 ]; then
    echo "[ERROR]input error"
    echo "[ERROR]bash $0 {op_type} {soc_version} {output_path} {opc_info_csv}(optional)"
    exit 1
  fi
  op_type=$1
  output_path=$3
  workdir=$(cd $(dirname $0); pwd)

  # step0: gen task
  sed -i 's/\r//' ${workdir}/../binary_config/binary_auto_fuzz_json.ini
  source build_env.sh
  task_path=${output_path}/opc_cmd/${op_type}
  [ -d "${task_path}/" ] || mkdir -p ${task_path}/
  rm -f ${task_path}/*
  # 刷新二进制config json
  # bash binary_fuzz_json.sh $1 $2

  if [ $# -gt 4 ]; then
    bash build_binary_single_op_gen_task.sh $1 $2 $3 ${task_path} $4
  else
    bash build_binary_single_op_gen_task.sh $1 $2 $3 ${task_path}
  fi

  get_thread_num ${op_type}
  thread_num=$?
  # step1: exe task
  bash build_binary_single_op_exe_task.sh ${task_path} ${thread_num} $3
}
set -o pipefail
main "$@"|gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
