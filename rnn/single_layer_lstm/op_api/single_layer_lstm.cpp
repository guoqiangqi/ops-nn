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
 * MAX_HIDDEN does not move with the dtype either, for the same reason: what bounds it is W_hh^T,
 * and W_hh^T is fp32 at fp16 and bf16 too.
 *
 * WHAT BOUNDS MAX_HIDDEN IS L1 RESIDENCY, NOT L0B. It was L0B: phase B fed the cube one whole
 * [H, H] fp32 tile per gate, so H * H * 4 <= 64 KB gave exactly 128. Phase B now blocks its K axis
 * the way phase A always has (SingleLayerLstmFwd::PickKChunk), so L0B takes a SLICE and the whole
 * tiles stay in L1 -- where all four gates are resident for the entire sequence, which is the point
 * of the kernel being persistent. What is left is 4 * H * CeilAlign(H, 16) * 4 bytes against L1's
 * 512 KB, and the largest multiple of 8 under it is 176: 506880 bytes at the friendliest stripe,
 * against 577024 at 184. Measured, not derived, by sweeping H through
 * SingleLayerLstmBudget::PickRowStripe at B=2, T=1, at both widths. */
constexpr int64_t C0_BYTES = 32;
constexpr int64_t C0_FP32 = 8;
constexpr int64_t MIN_HIDDEN = 8;
constexpr int64_t MAX_HIDDEN = 176;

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
    const int64_t inBytes = WidthOf(x->GetDataType());
    if (inBytes == 0) {
        return no("x must be float32, float16 or bfloat16");
    }
    if (initH->GetDataType() != x->GetDataType()) {
        return no("initH must have the same dtype as x");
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
    /* The two extents do not share a rule -- see the comment on C0_BYTES above. Say which one broke
     * and at what width, because "must be a multiple of 8" is wrong half the time here. */
    if (inputSize % (C0_BYTES / inBytes) != 0) {
        return no(inBytes == 4 ? "input_size must be a multiple of 8 at float32"
                               : "input_size must be a multiple of 16 at float16 and bfloat16");
    }
    if (hidden % C0_FP32 != 0) {
        return no("hidden_size must be a multiple of 8 at every dtype -- the recurrence and the "
                  "epilogue are float32 whatever the caller's width is");
    }
    if (hidden < MIN_HIDDEN) {
        return no("hidden_size must be at least 8");
    }
    /* THE 176 CEILING IS W_hh^T's RESIDENCY IN L1, AND AT T == 1 THERE IS NO RESIDENCY. One timestep
     * is not a recurrence -- h_1 depends only on the GIVEN h_0 -- so the operator degenerates to a
     * single [B, I+H] x [I+H, 4H] GEMM and nothing has to stay in L1 across steps. What replaces
     * this bound is the fused GEMM's own, and that one is not a constant: it depends on input_size
     * as well as hidden_size, so it is asked of PickFusedRowStripe below rather than written here
     * as a number. */
    if (steps > 1 && hidden > MAX_HIDDEN) {
        return no("hidden_size must be within [8, 176] at T > 1: all four gates' [H, H] tiles of "
                  "W_hh^T stay resident in L1 (512 KB) for the whole sequence, and they are float32 "
                  "at every dtype");
    }

    const uint32_t rowsPerBlock =
        SingleLayerLstmFwd::PickRowsPerBlock(static_cast<uint32_t>(batch), SingleLayerLstmBudget::MAX_CLUSTERS);
    if (rowsPerBlock == 0) {
        return no("no rows-per-cluster split divides this batch exactly");
    }
    /* THE SAME PICKERS THE TILING USES, IN THE SAME ORDER. This check exists so an unsupported shape
     * falls back instead of dying at launch, so it has to be the tiling's own decision and not a
     * looser approximation of it -- and at T == 1 that decision is "fused first, persistent second"
     * (SingleLayerLstmTilingFunc). Asking only the persistent picker here would decline every shape
     * the fast path exists to accept. */
    uint32_t tChunk = 0;
    uint32_t kChunk = 0;
    /* `nWide` AND `aStream` ARE PASSED HERE TOO, EVEN THOUGH NOTHING READS THEM BACK.
     * PickFusedRowStripe REFUSES rather than hand an N-blocked tiling to a caller that cannot
     * receive the width, so a call without them asks a different question than the tiling asks --
     * and giving the tiling's own answer is this gate's entire job. Omitting them would fall back
     * on every hidden_size past 1024 at T == 1 while the operator ran it perfectly well. */
    uint32_t nWide = 0;
    uint32_t aStream = 0;
    /* And `nCube` for the persistent path, for exactly the same reason: PickRowStripe's second pass
     * refuses rather than hand an N-blocked tiling to a caller that cannot receive the width, so a
     * call without it asks a NARROWER question than the tiling asks. MAX_HIDDEN above is what
     * decides those shapes today -- this keeps the two pickers in step whatever that bound becomes. */
    uint32_t nCube = 0;
    if (steps == 1 && SingleLayerLstmBudget::PickFusedRowStripe(
                          static_cast<uint32_t>(batch), rowsPerBlock, static_cast<uint32_t>(inputSize),
                          static_cast<uint32_t>(hidden), static_cast<uint32_t>(inBytes), &kChunk, &nWide,
                          &aStream) != 0) {
        return true;
    }
    if (SingleLayerLstmBudget::PickRowStripe(static_cast<uint32_t>(batch), rowsPerBlock,
                                             static_cast<uint32_t>(inputSize), static_cast<uint32_t>(hidden),
                                             static_cast<uint32_t>(steps), static_cast<uint32_t>(inBytes), &tChunk,
                                             &kChunk, &nCube) == 0) {
        return no("no row stripe fits on chip at this batch, input_size, hidden_size and T");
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
