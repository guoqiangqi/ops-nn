#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

IMPL_FILE_NAME="all_ops_impl_mode.ini"
FILE_NAME="$(basename $0)"

source get_threadnum_with_op.sh
source build_env.sh

main() {
  local workdir=$(
    cd $(dirname $0)
    pwd
  )
  local binary_config_file=$1
  local op_type=$2
  local soc_version=$3
  local soc_version_lower=${soc_version,,}
  local impl_mode_name=$4

  local python_arg=${HI_PYTHON}
  if [ "${python_arg}" = "" ]; then
    python_arg="python3"
  fi

  TARGET_DIR="$(realpath "${workdir}/../../../")"
  mkdir -p "${TARGET_DIR}/build/binary/${soc_version}/binary_json_temp"

  local binary_config_new_path="${TARGET_DIR}/build/binary/${soc_version}/binary_json_temp"
  local binary_config_name=${binary_config_file##*/}
  local binary_config_name_prefix=${binary_config_name%.*}
  local binary_config_new_full_path="${binary_config_new_path}/${binary_config_name_prefix}_${impl_mode_name}.json"
  ${python_arg} ${workdir}/gen_opc_json_with_impl_mode.py ${binary_config_file} ${binary_config_new_full_path} ${impl_mode_name}

  # TODO: 需要在build目录下存放
  echo "${binary_config_new_full_path}"
  exit 0
}
set -o pipefail
main "$@"
