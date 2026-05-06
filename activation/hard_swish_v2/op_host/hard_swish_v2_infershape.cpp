/**
 * This file is a part of the CANN Open Software.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr int64_t INDEX_0 = 0;
}

static ge::graphStatus InferShapeHardSwishV2(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    auto xShape = context->GetInputShape(INDEX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    auto yShape = context->GetOutputShape(INDEX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HardSwishV2).InferShape(InferShapeHardSwishV2);
} // namespace ops
