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
 * \file lstm_grad.cpp
 * \brief
 */
#include "lstm_grad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(LstmGrad);

namespace {
using LstmGradResult = std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                                  const aclTensor*>;

const LstmGradResult LSTM_GRAD_NULLPTR_INNER = LstmGradResult(nullptr, nullptr, nullptr, nullptr, nullptr);
} // namespace

const LstmGradResult LstmGrad(const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH,
                              const aclTensor* initC, const aclTensor* h, const aclTensor* c, const aclTensor* i,
                              const aclTensor* j, const aclTensor* f, const aclTensor* o, const aclTensor* tanhc,
                              const aclTensor* dy, const aclTensor* dh, const aclTensor* dc,
                              const aclTensor* seqLengthOptional, const char* direction, const char* gateOrder,
                              aclTensor* dwOut, aclTensor* dbOut, aclTensor* dxOut, aclTensor* dhPrevOut,
                              aclTensor* dcPrevOut, aclOpExecutor* executor)
{
    L0_DFX(LstmGrad, x, w, b, initH, initC, h, c, i, j, f, o, tanhc, dy, dh, dc, seqLengthOptional, direction,
           gateOrder, dwOut, dbOut, dxOut, dhPrevOut, dcPrevOut);

    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "LstmGrad is implemented for ascend950 only.");
        return LSTM_GRAD_NULLPTR_INNER;
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        LstmGrad, OP_INPUT(x, w, b, initH, initC, h, c, i, j, f, o, tanhc, dy, dh, dc, seqLengthOptional),
        OP_OUTPUT(dwOut, dbOut, dxOut, dhPrevOut, dcPrevOut), OP_ATTR(direction, gateOrder));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "LstmGrad ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return LSTM_GRAD_NULLPTR_INNER);

    return LstmGradResult(dwOut, dbOut, dxOut, dhPrevOut, dcPrevOut);
}

} // namespace l0op
