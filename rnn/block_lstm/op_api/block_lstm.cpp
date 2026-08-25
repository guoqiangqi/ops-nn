/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "block_lstm.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
using namespace op;

namespace l0op {
OP_TYPE_REGISTER(BlockLstm);

aclnnStatus BlockLstm(const aclIntArray* seqLenMax, const aclTensor* x, const aclTensor* csPrev,
                      const aclTensor* hPrev, const aclTensor* w, const aclTensor* wci, const aclTensor* wcf,
                      const aclTensor* wco, const aclTensor* b, double forgetBias, double cellClip,
                      bool usePeephole, const char* gateOrder, aclTensor* iOut, aclTensor* csOut, aclTensor* fOut,
                      aclTensor* oOut, aclTensor* ciOut, aclTensor* coOut, aclTensor* hOut,
                      aclOpExecutor* executor)
{
    L0_DFX(BlockLstm, seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b, forgetBias, cellClip, usePeephole,
           gateOrder, iOut, csOut, fOut, oOut, ciOut, coOut, hOut);

    auto slmTensor = executor->ConvertToTensor(seqLenMax, op::ToOpDataType(ACL_INT64));

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        BlockLstm,
        OP_INPUT(slmTensor, x, csPrev, hPrev, w, wci, wcf, wco, b),
        OP_OUTPUT(iOut, csOut, fOut, oOut, ciOut, coOut, hOut),
        OP_ATTR((float)forgetBias, (float)cellClip, usePeephole, gateOrder));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "BlockLstm ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

} // namespace l0op
