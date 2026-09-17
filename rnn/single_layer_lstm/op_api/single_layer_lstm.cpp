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
/* THE FRACTAL IS 32 BYTES, SO ITS ELEMENT COUNT FOLLOWS THE DTYPE, AND THE TWO EXTENTS DO NOT USE
 * THE SAME ONE.
 *
 * input_size is phase A's K axis, and phase A is the only place the caller's dtype reaches the
 * cube -- so I must be a multiple of 8 at fp32 and 16 at fp16 and bf16.
 *
 * hidden_size is bounded by the fp32 fractal at every dtype, because the recurrence and the whole
 * epilogue are fp32 whatever the caller's width is: every strided UB copy there states its row
 * pitch in 32-byte blocks, and 8 floats is exactly one block.
 *
 * THERE IS NO MAX_HIDDEN, AND ITS REMOVAL IS THE POINT OF THE TILING BELOW IT. It was 128 while
 * the recurrence sent one WHOLE gate to L0B (H*H*4 <= 64 KB), then 176 while the four gates had to
 * stay resident in L1 (4*H*H*4 <= 512 KB). Both axes of that GEMM are now tiled and the weights
 * stream GM -> L1 -> L0B when residency stops being possible, so no buffer's footprint grows with
 * hidden_size on its own any more. What still does is h_{t-1}, held whole in L1 as
 * [rowsPerBlock, H], and at the narrow dtypes the UB chunk that widens W_hh^T -- and rowsPerBlock
 * is itself chosen against those, because the grid walks the batch in blocks rather than handing
 * one cluster a share proportional to B. A constant here could not express any of that, which is
 * why there is no longer one.
 *
 * This is a COARSE gate; SingleLayerLstmBudget::PickRowChunk does the exact test, and it does it by
 * calling the same two feasibility functions the tiling will. */
constexpr int64_t C0_BYTES = 32;
constexpr int64_t C0_FP32 = 8;
constexpr int64_t MIN_HIDDEN = 8;

/* Element width in bytes, or 0 for a dtype this operator does not implement. */
int64_t WidthOf(DataType dt)
{
    if (dt == DataType::DT_FLOAT) {
        return 4;
    }
    if (dt == DataType::DT_FLOAT16 || dt == DataType::DT_BF16) {
        return 2;
    }
    return 0;
}
} // namespace

/* THIS GATE HAS TO BE AT LEAST AS STRICT AS THE TILING IT FRONTS. The node is chosen while the
 * executor is being built, so a tiling refusal after this point kills the whole aclnnLSTM call
 * instead of falling back to DynamicRNN.
 *
 * IT DOES NOT SEE THE BIAS, and the bias is the one input whose dtype does not follow x: the
 * operator takes it as DT_FLOAT in all three combinations, because it reaches the cube through the
 * bias table. Converting it is the CALLER's job, and aclnn_lstm.cpp's PrepareBias does it -- if
 * that conversion is ever removed, tiling refuses the node and the whole call fails rather than
 * falling back here. */
bool SingleLayerLstmSupports(const aclTensor* x, const aclTensor* initH, const char* direction, const char** reason)
{
    /* EVERY `false` NAMES ITSELF. On ascend950 the caller no longer falls back to DynamicRNN when
     * this returns false -- it reports the refusal -- and "this operator declined" is not a
     * diagnosis. The shape that declined has to say which rule it broke, or the caller is left
     * bisecting their own arguments against a gate they cannot see. */
    auto no = [reason](const char* why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };

    if (x == nullptr || initH == nullptr || direction == nullptr) {
        return no("x, initH or direction is null");
    }
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        return no("this operator is implemented for ascend950 only");
    }
    /* THE OPERATOR'S WIDTH IS initH's, NOT x's. x is DT_FLOAT in every combination the OpDef
     * declares -- in a stacked LSTM it is the previous layer's h, which this operator hands over at
     * fp32, and narrowing it in between is an intermediate rounding the reference does not do. What
     * follows sizes the cube's tiles by the width of the weights and of y, and initH carries it. */
    const int64_t inBytes = WidthOf(initH->GetDataType());
    if (inBytes == 0) {
        return no("initH must be float32, float16 or bfloat16");
    }
    if (x->GetDataType() != DataType::DT_FLOAT) {
        return no("x must be float32 -- it is the inter-layer activation and is never narrowed");
    }
    if (strcmp(direction, "UNIDIRECTIONAL") != 0) {
        return no("only UNIDIRECTIONAL is implemented");
    }

    const op::Shape& xShape = x->GetViewShape();
    const op::Shape& hShape = initH->GetViewShape();
    if (xShape.GetDimNum() != 3 || hShape.GetDimNum() == 0) {
        return no("x must be [T, B, I] and initH must have at least one dimension");
    }
    const int64_t steps = xShape.GetDim(0);
    const int64_t batch = xShape.GetDim(1);
    const int64_t inputSize = xShape.GetDim(2);
    const int64_t hidden = hShape.GetDim(hShape.GetDimNum() - 1);
    if (steps <= 0 || batch <= 0 || inputSize <= 0 || hidden <= 0) {
        return no("every extent of T, B, input_size and hidden_size must be positive");
    }
    /* BOTH EXTENTS NOW SHARE ONE RULE. input_size used to need 16 at the narrow dtypes because
     * phase A took the caller's width into the cube; it takes fp32 there now, so the fp32 fractal
     * governs both. */
    if (inputSize % C0_FP32 != 0) {
        return no("input_size must be a multiple of 8 at every dtype -- both phases feed the cube "
                  "float32, whatever the caller's width is");
    }
    if (hidden % C0_FP32 != 0) {
        return no("hidden_size must be a multiple of 8 at every dtype -- the recurrence and the "
                  "epilogue are float32 whatever the caller's width is");
    }
    /* A LOWER BOUND ONLY. There is no upper one -- see the note on MIN_HIDDEN above. */
    if (hidden < MIN_HIDDEN) {
        return no("hidden_size must be at least 8 -- one float32 fractal");
    }

    /* THE ROWS ONE CLUSTER HOLDS ON CHIP, NOT THE ROWS IT OWNS. The grid walks the batch in blocks
     * of this size, so a large batch no longer has to fit a proportionally large h_{t-1} tile in
     * L1 -- which is what used to turn B=16384 away at hidden_size 512. Zero means not even one row
     * fits, and that is a genuine refusal. SingleLayerLstmTilingFunc makes the same call. */
    const uint32_t rowsPerBlock = SingleLayerLstmBudget::PickRowChunk(
        static_cast<uint32_t>(batch), static_cast<uint32_t>(hidden), static_cast<uint32_t>(steps),
        static_cast<uint32_t>(inputSize), static_cast<uint32_t>(inBytes));
    if (rowsPerBlock == 0) {
        return no("the persistent recurrence does not fit on chip at this hidden_size and T, even with "
                  "one batch row per cluster");
    }
    return true;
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
                      aclOpExecutor* executor, int64_t logicalInputSize, int64_t logicalHiddenSize)
{
    L0_DFX(SingleLayerLstm, x, w, b, initH, initC, seqLengthOptional, direction, gateOrder, yOut, outputHOut, outputCOut, iOut,
           jOut, fOut, oOut, tanhcOut, logicalInputSize, logicalHiddenSize);

    /* The kernel is registered for ascend950 only. Returning the nullptr tuple here rather than
     * launching lets the caller report an unsupported-SoC error instead of the framework refusing at
     * binary lookup with "binary_info_config.json of socVersion [...] does not support opType", which
     * says nothing about which operator the caller asked for. */
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "SingleLayerLstm is implemented for ascend950 only.");
        return LSTM_NULLPTR_INNER;
    }

    auto ret = INFER_SHAPE(SingleLayerLstm, OP_INPUT(x, w, b, initH, initC, seqLengthOptional),
                           OP_OUTPUT(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut),
                           OP_ATTR(direction, gateOrder, logicalInputSize, logicalHiddenSize));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SingleLayerLstm InferShape failed."),
             return LSTM_NULLPTR_INNER);

    ret = ADD_TO_LAUNCHER_LIST_AICORE(SingleLayerLstm, OP_INPUT(x, w, b, initH, initC, seqLengthOptional),
                                           OP_OUTPUT(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut),
                                           OP_ATTR(direction, gateOrder, logicalInputSize, logicalHiddenSize));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SingleLayerLstm ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return LSTM_NULLPTR_INNER);

    return SingleLayerLstmResult(yOut, outputHOut, outputCOut, iOut, jOut, fOut, oOut, tanhcOut);
}

} // namespace l0op
