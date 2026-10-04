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
 * \file fused_mat_mul_sigmoid.cpp
 * \brief
 */

#include "fused_mat_mul_sigmoid.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FusedMatMulSigmoid);

const aclTensor* FusedMatMulSigmoid(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, bool transposeX1,
                                    bool transposeX2, aclOpExecutor* executor)
{
    L0_DFX(FusedMatMulSigmoid, x1, x2, bias, transposeX1, transposeX2);
    auto output = executor->AllocTensor(x1->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    CHECK_RET(output != nullptr, nullptr);
    auto ret = INFER_SHAPE(FusedMatMulSigmoid, OP_INPUT(x1, x2, bias), OP_OUTPUT(output),
                           OP_ATTR(transposeX1, transposeX2));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "InferShape failed.");
        return nullptr;
    }
    ret = ADD_TO_LAUNCHER_LIST_AICORE(FusedMatMulSigmoid, OP_INPUT(x1, x2, bias), OP_OUTPUT(output),
                                      OP_ATTR(transposeX1, transposeX2));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return output;
}
} // namespace l0op
