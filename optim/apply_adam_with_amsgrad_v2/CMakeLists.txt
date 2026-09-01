# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ApplyAdamWithAmsgradV2 为纯原型算子（REG_OP 定义于 common/inc/op_graph/op_nn_proto_extend.h），
# 本目录仅承载图模式 InferDataType 推导注册，无 op_host def / tiling / kernel 实现。
add_all_modules_sources(OPTYPE apply_adam_with_amsgrad_v2 ACLNNTYPE aclnn_exclude)
