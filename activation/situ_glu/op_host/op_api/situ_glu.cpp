/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu.cpp
 * \brief
 */
#include "situ_glu.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(SituGlu);

const aclTensor* SituGlu(const aclTensor* x, const aclTensor* weightOptional, const aclTensor* groupIndexOptional,
                         int64_t dim, double beta, double linearBeta, bool activateLeft, bool highPrecision,
                         aclOpExecutor* executor)
{
    L0_DFX(SituGlu, x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft, highPrecision);

    // 输出 shape：与 x 同 rank，dim 轴减半（dim 合法性、偶数性由 aclnn 层校验）。
    auto outShape = x->GetViewShape();
    int64_t rank = static_cast<int64_t>(outShape.GetDimNum());
    int64_t cutDim = dim < 0 ? dim + rank : dim;
    outShape[cutDim] = outShape[cutDim] / 2;
    auto out = executor->AllocTensor(outShape, x->GetDataType(), Format::FORMAT_ND);
    if (out == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc out tensor failed.");
        return nullptr;
    }

    // weight/group_index 为可选输入，缺省时传 nullptr（由 tiling/kernel 判空跳过对应逻辑）。
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        SituGlu, OP_INPUT(x, weightOptional, groupIndexOptional), OP_OUTPUT(out),
        OP_ATTR(dim, static_cast<float>(beta), static_cast<float>(linearBeta), activateLeft, highPrecision));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SituGluAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
    return out;
}
} // namespace l0op
