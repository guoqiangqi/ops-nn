/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "util/shape_util.h"
#include <algorithm>
#include <cstdint>

using namespace ge;

namespace ops {

// 占位 clamp shape 判定：含 -1 未知维或恰为 {-2} 秩未知形态时跳过 size 校验
// （动态 shape 放行，具体化后由运行期重走校验）
static bool IsUnknownClampShape(const gert::Shape& s)
{
    return Ops::Base::IsUnknownShape(s) || Ops::Base::IsUnknownRank(s);
}

static ge::graphStatus InferShape4ActsULQ(gert::InferShapeContext* context)
{
    const gert::Shape* data_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, data_shape);
    const gert::Shape* cmin_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmin_shape);
    const gert::Shape* cmax_shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmax_shape);

    bool is_dynamic_min = IsUnknownClampShape(*cmin_shape);
    OP_CHECK_IF(cmin_shape->GetShapeSize() != 1 && !is_dynamic_min,
                OP_LOGE(context, "The size of clamp_min must be 1!"), return ge::GRAPH_FAILED);

    bool is_dynamic_max = IsUnknownClampShape(*cmax_shape);
    OP_CHECK_IF(cmax_shape->GetShapeSize() != 1 && !is_dynamic_max,
                OP_LOGE(context, "The size of clamp_max must be 1!"), return ge::GRAPH_FAILED);

    for (int i = 0; i < 4; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
        *output_shape = *data_shape;
    }
    OP_LOGI(context->GetNodeName(), "ActsULQ output shape: %s.", Ops::Base::ToString(*data_shape).c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ActsULQ).InferShape(InferShape4ActsULQ);

} // namespace ops
