/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/common/op_error_check.h"
#include "gemm_symm_inplaced.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GemmSymmInplaced);

aclTensor* GemmSymmInplaced(const aclTensor* a, const aclTensor* b, aclTensor* cRef, float alpha, float beta,
                            const char* side, const char* fillMode, bool transposeX1, bool transposeX2,
                            aclOpExecutor* executor)
{
    L0_DFX(GemmSymmInplaced, a, b, cRef, alpha, beta, side, fillMode, transposeX1, transposeX2);

    // No INFER_SHAPE call: the in-place cRef carries the complete output
    // descriptor (same-name input/output port), so the launcher consumes it
    // directly and the registered infer-shape hook is unnecessary here.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(GemmSymmInplaced, OP_INPUT(a, b, cRef), OP_OUTPUT(cRef),
                                           OP_ATTR(alpha, beta, side, fillMode, transposeX1, transposeX2));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return cRef;
}

} // namespace l0op
