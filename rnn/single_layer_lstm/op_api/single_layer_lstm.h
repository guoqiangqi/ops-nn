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
 * \file single_layer_lstm.h
 * \brief Level-0 wrapper for the SingleLayerLstm operator (single layer, single direction).
 */
#ifndef OP_API_INC_LEVEL0_OP_SINGLE_LAYER_LSTM_H_
#define OP_API_INC_LEVEL0_OP_SINGLE_LAYER_LSTM_H_

#include <cstdint>
#include "opdev/op_executor.h"

namespace l0op {

/* Whether a SingleLayerLstm node may be built for this call.
 *
 * WHY A PREDICATE RATHER THAN JUST TRYING: aclnn picks the L0 node while BUILDING the executor, and
 * tiling refuses at LAUNCH time. A refusal after the node is already in the graph is fatal to the
 * whole aclnnLSTM call -- it is not a fallback to DynamicRNN. So everything tiling can refuse for
 * has to be decidable here, before the choice is made.
 *
 * It answers with the SAME arithmetic tiling uses: single_layer_lstm_budget.h is plain C++ and is
 * included by both, so the on-chip feasibility test cannot drift between the two. The dtype, the
 * attribute and the alignment rules are re-stated here because tiling states them in its own error
 * messages; those are the lines to keep in step when either side changes.
 *
 * `x` is [T, B, I]; `initH` is [1, B, H] or [B, H]. A null `initH` means the caller passed no hx,
 * which this operator cannot express (its init_h is REQUIRED), so the answer is false.
 *
 * `reason`, when given, receives a static string naming the rule that was broken. It is written
 * ONLY on a false answer. On ascend950 the caller REPORTS a refusal rather than quietly choosing
 * another node, so a refusal has to be able to describe itself. */
bool SingleLayerLstmSupports(const aclTensor* x, const aclTensor* initH, const char* direction,
                             const char** reason = nullptr);

/* One SingleLayerLstm node. `w` is the FUSED weight [I+H, 4H] with the input rows first and the hidden rows
 * already transposed; `b` is [4H]; `initH` and `initC` are [B, H]. The eight outputs, in order:
 * y, outputH, outputC, i, j, f, o, tanhc -- each [T, B, H].
 *
 * `direction` is passed through so a future reverse-direction kernel can be selected here without
 * changing the caller; the current kernel refuses anything but "UNIDIRECTIONAL" in tiling.
 * The optional logical extents describe zero-padded storage; -1 uses its physical extent.
 * Explicit values must satisfy 0 <= logicalInputSize <= I and 0 < logicalHiddenSize <= H.
 * With biasHhOptional, b and biasHhOptional are separate [4H] biases at x's dtype;
 * the kernel sums them in FP32. Without it, b is the already fused bias. */
const std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                 const aclTensor*, const aclTensor*, const aclTensor*>
SingleLayerLstm(const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH,
                const aclTensor* initC, const aclTensor* seqLengthOptional, const char* direction,
                const char* gateOrder, aclTensor* yOut, aclTensor* outputHOut, aclTensor* outputCOut, aclTensor* iOut,
                aclTensor* jOut, aclTensor* fOut, aclTensor* oOut, aclTensor* tanhcOut, aclOpExecutor* executor,
                int64_t logicalInputSize = -1, int64_t logicalHiddenSize = -1,
                const aclTensor* biasHhOptional = nullptr);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_OP_SINGLE_LAYER_LSTM_H_
