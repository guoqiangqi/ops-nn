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
 * \file lamb_apply_optimizer_assign_infershape.cpp
 * \brief LambApplyOptimizerAssign InferShape（broadcast 类，12-in / 3-out）
 *
 * 设计（references/06-framework-integration.md §3.1 首选路径）：
 *  - 优先 `Ops::Base::InferShape4Broadcast(context, 12)` 对 12 路 input 做 multi-input
 *    broadcast 推断，写入 output0 (update) shape
 *  - 三个输出 (update, v_out, m_out) 与 max_bro_shape 物理形状完全一致
 *    （design/01-semantics.md §1），故把 output0 shape 拷贝到 output1/output2
 *  - InferDataType：3 路输出 dtype 全部 = input0 (grad) dtype（Phase 1 §1.1.4 路径 A 不降精度）
 *
 * 兼容性：
 *  - 12 路 input 可允许 8 路 scalar (1,) / 与主张量 rank 相同 stride 0 两种形态
 *    （都被 Ops::Base::InferShape4Broadcast 兼容，标量永不影响 bro 形状）
 *  - rank=0 标量退化为 (1,)
 *  - 校验 rank ≤ 8 由后续 TilingFunc 强校验（H8）
 */

#include "infershape_broadcast_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr size_t kLambApplyOptimizerAssignInputNum  = 12;
static constexpr size_t kLambApplyOptimizerAssignOutputNum = 3;

static ge::graphStatus InferShapeForLambApplyOptimizerAssign(gert::InferShapeContext* context)
{
    OP_LOGI("LambApplyOptimizerAssign", "Begin InferShapeForLambApplyOptimizerAssign");
    // 12 路 input → output0 (update)
    auto ret = Ops::Base::InferShape4Broadcast(context, kLambApplyOptimizerAssignInputNum);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "LambApplyOptimizerAssign: InferShape4Broadcast(12) failed");
        return ret;
    }
    // output1 (v_out) / output2 (m_out) 复制 output0 shape
    auto* out0 = context->GetOutputShape(0);
    if (out0 == nullptr) {
        OP_LOGE(context,
                "LambApplyOptimizerAssign: output0 shape is nullptr after InferShape4Broadcast");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < kLambApplyOptimizerAssignOutputNum; ++i) {
        auto* outI = context->GetOutputShape(i);
        if (outI == nullptr) {
            OP_LOGE(context, "LambApplyOptimizerAssign: output%zu shape is nullptr", i);
            return ge::GRAPH_FAILED;
        }
        *outI = *out0;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LambApplyOptimizerAssign)
    .InferShape(InferShapeForLambApplyOptimizerAssign);

}  // namespace ops
