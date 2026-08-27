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
 * \file aclnn_lstm_backward_v2.h
 * \brief LSTM backward on ascend950, backed by the single-launch LstmGrad kernel.
 *
 * RELATION TO aclnnLstmBackward
 * -----------------------------
 * The parameter list is aclnnLstmBackward's, unchanged. What differs is underneath: the whole layer's
 * BPTT sweep happens in ONE kernel launch per layer. Of the five products only dh = dG_t @ W_hh and
 * dc_prev = dc * f_t are serial in time; dw, dx and db are each a single GEMM or reduction over all
 * of T once the sweep is done. Packaging the layer as one unit rather than differentiating step by
 * step is worth a measured 2.0x.
 *
 * ITS INPUTS ARE aclnnLstmV2's OUTPUTS, UNMODIFIED. h, c, i, j, f, o and tanhc are the archive that
 * interface produced, consumed here without reshaping.
 *
 * dy AGAINST dh / dc -- three different gradients, and conflating them double-counts one:
 *   dy [T, B, H]                  gradient of the OUTPUT SEQUENCE, present at every step
 *   dh [numLayers, B, H]          gradient of the returned FINAL hidden state
 *   dc [numLayers, B, H]          gradient of the returned FINAL cell state
 *
 * WHAT IT REFUSES, AND WHY IT REFUSES RATHER THAN FALLING BACK
 *   bidirectional / batchSizesOptional / dropout != 0 / dtype other than fp32 -- the same set
 *   aclnnLstmV2 refuses, for the same reasons. Accepting them here would produce a gradient for a
 *   forward pass that cannot be computed.
 *
 * dw AND db ARE NOT BIT-REPRODUCIBLE. The batch axis is the cluster axis, so every cluster holds a
 * partial sum and the join is a GM atomic add, which fixes no summation order. The last bits of the
 * weight and bias gradients therefore move between runs, by the same order as fp32 reduction itself.
 * dxOut has no cross-cluster reduction and is bit-identical. Do not build an equivalence check on
 * reproducibility of dparamsOut.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_LSTM_BACKWARD_V2_H_
#define OP_API_INC_LEVEL2_ACLNN_LSTM_BACKWARD_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnLstmBackwardV2's first-phase interface: computes the workspace size.
 * @domain aclnn_ops_train
 *
 * @param [in] input: the forward's input sequence, [time_step, batch, input_size] or
 *   [batch, time_step, input_size] when batchFirst. DT_FLOAT.
 * @param [in] hx: exactly two tensors, h_0 and c_0, each [numLayers, batch, hidden_size].
 * @param [in] params: the forward's weights and biases, PyTorch flat-weight order.
 * @param [in] dy: gradient of the last layer's output sequence, shaped like input but hidden_size.
 * @param [in] dh: gradient of the final hidden state, [numLayers, batch, hidden_size].
 * @param [in] dc: gradient of the final cell state, [numLayers, batch, hidden_size].
 * @param [in] i, j, f, o: the forward's post-activation gate archives, numLayers tensors each.
 * @param [in] h, c: the forward's per-step hidden and cell states, numLayers tensors each.
 * @param [in] tanhc: the forward's tanh(c_t) per step, numLayers tensors.
 * @param [in] batchSizesOptional: must be nullptr. Packed sequences are refused, not ignored.
 * @param [in] hasBias: whether params carries the two bias tensors per layer.
 * @param [in] numLayers: number of stacked layers, >= 1.
 * @param [in] dropout: must be 0.
 * @param [in] train: reserved.
 * @param [in] bidirectional: must be false.
 * @param [in] batchFirst: whether input, dy and dxOut put batch on the first axis.
 * @param [in] outputMask: accepted and validated for length 4, but all four gradients are produced
 *   regardless -- every output tensor must be a real buffer.
 * @param [out] dxOut: gradient of input, same shape as input.
 * @param [out] dhPrevOut: gradient of h_0, [numLayers, batch, hidden_size].
 * @param [out] dcPrevOut: gradient of c_0, [numLayers, batch, hidden_size].
 * @param [out] dparamsOut: gradients of params, entry by entry the same shapes as params.
 * @param [out] workspaceSize: bytes of device workspace the caller must allocate.
 * @param [out] executor: the op executor carrying the planned execution.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnLstmBackwardV2GetWorkspaceSize(
    const aclTensor* input, const aclTensorList* hx, const aclTensorList* params, const aclTensor* dy,
    const aclTensor* dh, const aclTensor* dc, const aclTensorList* i, const aclTensorList* j, const aclTensorList* f,
    const aclTensorList* o, const aclTensorList* h, const aclTensorList* c, const aclTensorList* tanhc,
    const aclTensor* batchSizesOptional, bool hasBias, int64_t numLayers, double dropout, bool train,
    bool bidirectional, bool batchFirst, const aclBoolArray* outputMask, aclTensor* dxOut, aclTensor* dhPrevOut,
    aclTensor* dcPrevOut, aclTensorList* dparamsOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnLstmBackwardV2's second-phase interface: runs the planned execution.
 */
ACLNN_API aclnnStatus aclnnLstmBackwardV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_LSTM_BACKWARD_V2_H_
