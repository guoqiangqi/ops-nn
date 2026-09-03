/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "version/metadef_version.h"
#include <cstdint>

using namespace ge;
using namespace Ops::Base;

namespace ops {
static constexpr size_t SC_IN_VAR_IDX = 0;
static constexpr size_t SC_OUT_VAR_IDX = 0;
static constexpr size_t SC_OUT_ARGMAX_IDX = 1;
static ge::graphStatus InferShape4Scatter(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do Infershape of Scatter.");
    const gert::Shape* var_shape = context->GetInputShape(SC_IN_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);

    gert::Shape* output_shape = context->GetOutputShape(SC_OUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    if (IsUnknownRank(*var_shape)) {
        OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to (-2, )");
        SetUnknownRank(*output_shape);

        return ge::GRAPH_SUCCESS;
    }

    // issue #5353: kernel 用 int32_t 计算数据线性地址，总元素数超过 INT32_MAX 时索引溢出。
    // 用短路判断（dim > LIMIT / totalElements）避免累乘自身溢出；未知维度(dim<0)跳过。
    const int64_t dimNum = static_cast<int64_t>(var_shape->GetDimNum());
    const int64_t kInt32IndexLimit = static_cast<int64_t>(INT32_MAX);
    int64_t totalElements = 1;
    for (int64_t i = 0; i < dimNum; ++i) {
        const int64_t dim = var_shape->GetDim(i);
        if (dim < 0) {
            continue; // 未知维度，不参与本次静态检查
        }
        if (dim > kInt32IndexLimit / totalElements) {
            OP_LOGE(context->GetNodeName(), "Scatter total elements exceeds int32 index limit (INT32_MAX), "
                                            "kernel index computation may overflow (issue #5353).");
            return ge::GRAPH_FAILED;
        }
        totalElements *= dim;
    }

    *output_shape = *var_shape;

    OP_LOGD(context->GetNodeName(), "output_shape = %s.", ToString(*output_shape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do ScatterInfershape.");

    return ge::GRAPH_SUCCESS;
}
// register infershape for Scatter op
IMPL_OP_INFERSHAPE(Scatter)
    .InferShape(InferShape4Scatter)
#if defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90200000
    .SetSupportPcieThrough()
#endif
    ;
} // namespace ops
