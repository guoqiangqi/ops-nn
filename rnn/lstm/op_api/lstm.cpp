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
 * \file lstm.cpp
 * \brief
 */
#include "lstm.h"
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

OP_TYPE_REGISTER(Lstm);

namespace {
using LstmResult = std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                              const aclTensor*, const aclTensor*, const aclTensor*>;

const LstmResult LSTM_NULLPTR_INNER = LstmResult(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr);
} // namespace

const LstmResult Lstm(const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH,
                      const aclTensor* initC, const aclTensor* seqLengthOptional, const char* direction,
                      const char* gateOrder, aclTensor* yOut, aclTensor* outputHOut, aclTensor* outputCOut,
                      aclTensor* iOut, aclTensor* jOut, aclTensor* fOut, aclTensor* oOut, aclTensor* tanhcOut,
                      aclOpExecutor* executor)
{
    L0_DFX(Lstm, x, w, b, initH, initC, seqLengthOptional, direction, gateOrder, yOut, outputHOut, outputCOut, iOut,
           jOut, fOut, oOut, tanhcOut);

    /* The kernel is registered for ascend950 only. Returning the nullptr tuple here rather than
     * launching lets the caller report an unsupported-SoC error instead of the framework refusing at
     * binary lookup with "binary_info_config.json of socVersion [...] does not support opType", which
     * says nothing about which operator the caller asked for. */
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Lstm is implemented for ascend950 only.");
        return LSTM_NULLPTR_INNER;
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Lstm, OP_INPUT(x, w, b, initH, initC, seqLengthOptional),
                                           OP_OUTPUT(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut),
                                           OP_ATTR(direction, gateOrder));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Lstm ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return LSTM_NULLPTR_INNER);

    return LstmResult(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut);
}

} // namespace l0op
