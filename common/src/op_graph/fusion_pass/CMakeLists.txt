# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.huaweicloud.com/legal/cann_v2/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

# 添加 fusion_pass 公共基类源文件（add_cube_utils_plugin_sources 仅收集 *.cc，本文件按任务要求以 .cpp 命名，显式挂载）
add_cube_utils_plugin_modules()
target_include_directories(${CUBE_UTILS_PLUGIN_NAME}_obj PRIVATE
    ${ASCEND_DIR}/include/external)
target_sources(${CUBE_UTILS_PLUGIN_NAME}_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/bias_optimize_quant_rollback_base.cpp)
