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

opc_task_name="opc_cmd.sh"
out_task_name="out_cmd.sh"
current_dir=$(cd $(dirname $0); pwd)
top_dir=${current_dir}/../../..
binary_param_dir=${top_dir}/build/tbe
impl_src_dir=${binary_param_dir}/ascendc
binary_config_dir=${binary_param_dir}/config
binary_temp_conf_dir=${binary_param_dir}/temp
if [ ! -d "${binary_config_dir}" ]; then
    mkdir -p "${binary_config_dir}"
fi
if [ ! -d "${binary_temp_conf_dir}" ]; then
    mkdir -p "${binary_temp_conf_dir}"
fi