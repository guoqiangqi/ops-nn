/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "block_lstm_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
using namespace op;

namespace l0op {
OP_TYPE_REGISTER(BlockLstmGrad);

aclnnStatus BlockLstmGrad(const aclIntArray* seqLenMax, const aclTensor* x, const aclTensor* csPrev,
                          const aclTensor* hPrev, const aclTensor* w, const aclTensor* wci, const aclTensor* wcf,
                          const aclTensor* wco, const aclTensor* b, const aclTensor* i, const aclTensor* cs,
                          const aclTensor* f, const aclTensor* o, const aclTensor* ci, const aclTensor* co,
                          const aclTensor* h, const aclTensor* csGrad, const aclTensor* hGrad, bool usePeephole,
                          const char* gateOrder, aclTensor* xGradOut, aclTensor* csPrevGradOut,
                          aclTensor* hPrevGradOut, aclTensor* wGradOut, aclTensor* wciGradOut,
                          aclTensor* wcfGradOut, aclTensor* wcoGradOut, aclTensor* bGradOut,
                          aclOpExecutor* executor)
{
    L0_DFX(BlockLstmGrad, seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b, i, cs, f, o, ci, co, h, csGrad, hGrad,
           usePeephole, gateOrder, xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut,
           wcoGradOut, bGradOut);

    auto slmTensor = executor->ConvertToTensor(seqLenMax, op::ToOpDataType(ACL_INT64));

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        BlockLstmGrad,
        OP_INPUT(slmTensor, x, csPrev, hPrev, w, wci, wcf, wco, b, i, cs, f, o, ci, co, h, csGrad, hGrad),
        OP_OUTPUT(xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut, wcoGradOut, bGradOut),
        OP_ATTR(usePeephole, gateOrder));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "BlockLstmGrad ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

} // namespace l0op
