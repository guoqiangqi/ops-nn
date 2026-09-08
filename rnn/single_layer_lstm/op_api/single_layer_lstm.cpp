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
 * \file single_layer_lstm.cpp
 * \brief
 */
#include "single_layer_lstm.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

/* The same header the tiling includes. It is plain C++ on purpose, so the on-chip feasibility test
 * below is literally the one tiling will run -- not a second copy of it. */
#include "../op_host/arch35/single_layer_lstm_budget.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SingleLayerLstm);

namespace {
/* fp32 fractal width. input_size and hidden_size must be multiples of it: every strided UB copy in
 * the epilogue expresses its row pitch in 32-byte blocks, and 8 floats is exactly one block. */
constexpr int64_t C0_FP32 = 8;
constexpr int64_t MIN_HIDDEN = 8;
/* One gate's [H, H] fp32 tile has to fit L0B's 64 KB. */
constexpr int64_t MAX_HIDDEN = 128;
} // namespace

bool SingleLayerLstmSupports(const aclTensor* x, const aclTensor* initH, const char* direction)
{
    if (x == nullptr || initH == nullptr || direction == nullptr) {
        return false;
    }
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        return false;
    }
    if (x->GetDataType() != DataType::DT_FLOAT) {
        return false;
    }
    if (strcmp(direction, "UNIDIRECTIONAL") != 0) {
        return false;
    }

    const op::Shape& xShape = x->GetViewShape();
    const op::Shape& hShape = initH->GetViewShape();
    if (xShape.GetDimNum() != 3 || hShape.GetDimNum() == 0) {
        return false;
    }
    const int64_t steps = xShape.GetDim(0);
    const int64_t batch = xShape.GetDim(1);
    const int64_t inputSize = xShape.GetDim(2);
    const int64_t hidden = hShape.GetDim(hShape.GetDimNum() - 1);
    if (steps <= 0 || batch <= 0 || inputSize <= 0 || hidden <= 0) {
        return false;
    }
    if (inputSize % C0_FP32 != 0 || hidden % C0_FP32 != 0) {
        return false;
    }
    if (hidden < MIN_HIDDEN || hidden > MAX_HIDDEN) {
        return false;
    }

    const uint32_t rowsPerBlock =
        SingleLayerLstmFwd::PickRowsPerBlock(static_cast<uint32_t>(batch), SingleLayerLstmBudget::MAX_CLUSTERS);
    if (rowsPerBlock == 0) {
        return false;
    }
    return SingleLayerLstmBudget::RecurrenceFits(static_cast<uint32_t>(batch), static_cast<uint32_t>(hidden),
                                                 static_cast<uint32_t>(steps), rowsPerBlock);
}

namespace {
using SingleLayerLstmResult = std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                              const aclTensor*, const aclTensor*, const aclTensor*>;

const SingleLayerLstmResult LSTM_NULLPTR_INNER = SingleLayerLstmResult(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr);
} // namespace

const SingleLayerLstmResult SingleLayerLstm(const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH,
                      const aclTensor* initC, const aclTensor* seqLengthOptional, const char* direction,
                      const char* gateOrder, aclTensor* yOut, aclTensor* outputHOut, aclTensor* outputCOut,
                      aclTensor* iOut, aclTensor* jOut, aclTensor* fOut, aclTensor* oOut, aclTensor* tanhcOut,
                      aclOpExecutor* executor)
{
    L0_DFX(SingleLayerLstm, x, w, b, initH, initC, seqLengthOptional, direction, gateOrder, yOut, outputHOut, outputCOut, iOut,
           jOut, fOut, oOut, tanhcOut);

    /* The kernel is registered for ascend950 only. Returning the nullptr tuple here rather than
     * launching lets the caller report an unsupported-SoC error instead of the framework refusing at
     * binary lookup with "binary_info_config.json of socVersion [...] does not support opType", which
     * says nothing about which operator the caller asked for. */
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "SingleLayerLstm is implemented for ascend950 only.");
        return LSTM_NULLPTR_INNER;
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SingleLayerLstm, OP_INPUT(x, w, b, initH, initC, seqLengthOptional),
                                           OP_OUTPUT(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut),
                                           OP_ATTR(direction, gateOrder));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SingleLayerLstm ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return LSTM_NULLPTR_INNER);

    return SingleLayerLstmResult(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut);
}

} // namespace l0op
