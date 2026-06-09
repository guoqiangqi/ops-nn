/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lamb_apply_weight_assign_infershape.cpp
 * \brief LambApplyWeightAssign InferShape（broadcast 类，5-in / 1-out）
 *
 * 设计（references/06-framework-integration.md §3.1 首选路径）：
 *  - 优先 `Ops::Base::InferShape4Broadcast(context, 5)` 对 5 路 input 做 multi-input
 *    broadcast 推断，写入 output0 (outParam) shape
 *  - 单输出 (outParam) 与 max_bro_shape 物理形状完全一致（design/01-semantics.md §1）
 *  - InferDataType：1 路输出 dtype = input0 (wNorm) dtype（Phase 1 §1.1.4 路径 A 不降精度）
 *
 * 兼容性：
 *  - 5 路 input 可允许 3 路 scalar (1,) / 与主张量 rank 相同 stride 0 两种形态
 *    （都被 Ops::Base::InferShape4Broadcast 兼容，标量永不影响 bro 形状）
 *  - rank=0 标量退化为 (1,)
 *  - 校验 rank ≤ 8 由后续 TilingFunc 强校验（H8）
 *
 * trap-019：注册名 = LambApplyWeightAssign（驼峰；与 OP_ADD / ASCENDC_TPL_ARGS_DECL / IMPL_OP_OPTILING 一致）
 */

#include "infershape_broadcast_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr size_t kLambApplyWeightAssignInputNum  = 5;
static constexpr size_t kLambApplyWeightAssignOutputNum = 1;

static ge::graphStatus InferShapeForLambApplyWeightAssign(gert::InferShapeContext* context)
{
    OP_LOGI("LambApplyWeightAssign", "Begin InferShapeForLambApplyWeightAssign");
    // 5 路 input → output0 (outParam)
    auto ret = Ops::Base::InferShape4Broadcast(context, kLambApplyWeightAssignInputNum);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "LambApplyWeightAssign: InferShape4Broadcast(5) failed");
        return ret;
    }
    auto* out0 = context->GetOutputShape(0);
    if (out0 == nullptr) {
        OP_LOGE(context,
                "LambApplyWeightAssign: output0 shape is nullptr after InferShape4Broadcast");
        return ge::GRAPH_FAILED;
    }
    // 单输出场景，只需校验 out0 非空（输出数 ≥ 1 直接由 InferShape4Broadcast 处理）
    (void)kLambApplyWeightAssignOutputNum;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LambApplyWeightAssign)
    .InferShape(InferShapeForLambApplyWeightAssign);

}  // namespace ops
