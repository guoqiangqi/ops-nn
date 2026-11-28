/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_emu_bf16x9.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MatmulEmuBf16x9);

const aclTensor* MatmulEmuBf16x9(const aclTensor* x, const aclTensor* w, const aclTensor* bias, op::DataType outDtype,
                                 bool transposeX, bool transposeW, aclOpExecutor* executor)
{
    L0_DFX(MatmulEmuBf16x9, x, w, bias, outDtype, transposeX, transposeW);

    auto out = executor->AllocTensor(outDtype, Format::FORMAT_ND, Format::FORMAT_ND);
    if (out == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                               "Failed to allocate the MatmulEmuBf16x9 output tensor; see the allocator error.");
        return nullptr;
    }

    auto ret = INFER_SHAPE(MatmulEmuBf16x9, OP_INPUT(x, w, bias), OP_OUTPUT(out), OP_ATTR(transposeX, transposeW));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_INFERSHAPE_ERROR,
                               "Failed to infer the output shape for MatmulEmuBf16x9, error code: %d.",
                               static_cast<int>(ret));
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(MatmulEmuBf16x9, OP_INPUT(x, w), OP_OUTPUT(out), OP_ATTR(transposeX, transposeW));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID,
                               "Failed to prepare the MatmulEmuBf16x9 kernel for execution, error code: %d.",
                               static_cast<int>(ret));
        return nullptr;
    }
    return out;
}

} // namespace l0op
