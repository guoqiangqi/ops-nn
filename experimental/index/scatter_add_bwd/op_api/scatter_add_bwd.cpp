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
 * \file scatter_add_bwd.cpp
 * \brief
 */
#include "scatter_add_bwd.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ScatterAddBwd);

std::tuple<const aclTensor*, const aclTensor*> ScatterAddBwd(const aclTensor* yGrad, const aclTensor* x,
                                                             const aclTensor* s, const aclTensor* indices,
                                                             aclOpExecutor* executor)
{
    L0_DFX(ScatterAddBwd, yGrad, x, s, indices);

    // 输出形状：x_grad 与 x 一致，s_grad 与 s 一致
    auto xShape = x->GetViewShape();
    auto sShape = s->GetViewShape();

    auto xGrad = executor->AllocTensor(xShape, x->GetDataType(), Format::FORMAT_ND);
    auto sGrad = executor->AllocTensor(sShape, s->GetDataType(), Format::FORMAT_ND);
    if (xGrad == nullptr || sGrad == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAddBwd alloc out tensor failed.");
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ScatterAddBwd, OP_INPUT(yGrad, x, s, indices), OP_OUTPUT(xGrad, sGrad));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ScatterAddBwd ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return std::tuple<const aclTensor*, const aclTensor*>(nullptr, nullptr);
    }

    return std::tie(xGrad, sGrad);
}

} // namespace l0op
