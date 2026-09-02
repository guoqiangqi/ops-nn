# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You should have received a copy of the License at
#
#     http://www.opensource.org/licenses/HWCL-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#/

# arch35-only op (Ascend950). Prototype identical to the built-in GE IR (canndev nn_batch_norm_ops.h)
# -> single ascend950 config, no soc isolation; A2/A3 paths untouched.
# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend950")
# 设置每种芯片类型对应的 tiling 文件目录（op_host 下哪个子目录的 tiling 文件参与编译）
set(SUPPORT_TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE l2_normalize ACLNNTYPE aclnn_exclude
                    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
