# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A5 接入（DESIGN.md §2.2 最小修改）：COMPUTE_UNIT/TILING_DIR 一一配对——
# ascend910b;ascend910_93 → "root"（占位：op_host/root/ 目录不存在，glob 结果为空 → 仅编根目录 A2/3
#   tiling 源，与现状严格一致；CMake 空串列表元素在无引号展开时会被丢弃，故不可用 "" 占位）；
# ascend950 → arch35（根目录 + op_host/arch35/ tiling 源同时编入，运行期分发桩执行 A5 实现）。
# 注意：DEPENDENCIES 必须置于参数末尾（scripts/util/dependency_parser.py 按 KEYS 白名单解析
# ops_config.txt，其后的未知名会被当作依赖算子；仓先例 log_softmax_v2 同款顺序）。
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend950")
set(SUPPORT_TILING_DIR "root" "root" "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE fused_linear_cross_entropy_loss_grad ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DEPENDENCIES mat_mul_v3)