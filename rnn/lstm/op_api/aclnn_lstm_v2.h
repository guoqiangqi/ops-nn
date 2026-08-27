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
 * \file aclnn_lstm_v2.h
 * \brief LSTM forward on ascend950, backed by the persistent single-launch Lstm kernel.
 *
 * RELATION TO aclnnLSTM
 * ---------------------
 * The parameter list is aclnnLSTM's, unchanged, so a caller moves between them without reshaping
 * anything. What differs is underneath: aclnnLSTM drives DynamicRNN, whose recurrence re-enters the
 * cube once per timestep; this interface drives Lstm, which holds the hidden weight in L1 and the
 * two states in UB for the whole sequence and issues ONE kernel launch per layer.
 *
 * WHAT THIS INTERFACE ACCEPTS
 *   fixed-length 3D input, any number of layers, batchFirst, with or without bias, fp32.
 *
 * WHAT IT REFUSES, AND WHY IT REFUSES RATHER THAN FALLING BACK
 *   bidirectional        the kernel implements one time direction; a reverse pass needs a second
 *                        kernel path, and the archive slicing that connects forward to backward is
 *                        indexed by time position, so it is not a matter of running the loop
 *                        backwards
 *   batchSizesOptional   packed (variable-length) sequences need the per-step batch to contract,
 *                        which the persistent recurrence does not do
 *   dropout != 0         no inter-layer dropout is applied here
 *   dtype other than fp32
 *
 * Each of those returns ACLNN_ERR_PARAM_INVALID with a message naming the parameter. A silent
 * fallback would compute a different function than the caller asked for, and for dropout and
 * bidirectional in particular the result stays smooth and plausible while being wrong.
 *
 * THE ARCHIVE IS ALWAYS PRODUCED. iOut / jOut / fOut / oOut / hOut / cOut / tanhCOut are the tensors
 * aclnnLstmBackwardV2 consumes, and they are written whether `train` is true or not: an output the
 * kernel skips returns whatever was in the caller's memory, which is not the same thing as returning
 * zero.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_LSTM_V2_H_
#define OP_API_INC_LEVEL2_ACLNN_LSTM_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnLstmV2's first-phase interface: computes the workspace size for the planned execution.
 * @domain aclnn_ops_train
 *
 * @param [in] input: the input sequence. [time_step, batch, input_size], or
 *   [batch, time_step, input_size] when batchFirst is true. DT_FLOAT.
 * @param [in] params: per-layer weights and biases, in PyTorch flat-weight order. Per layer:
 *   weight_ih [4*hidden_size, cur_input_size], weight_hh [4*hidden_size, hidden_size], and when
 *   hasBias also bias_ih [4*hidden_size], bias_hh [4*hidden_size]. Length is
 *   (hasBias ? 4 : 2) * numLayers.
 * @param [in] hx: exactly two tensors, h_0 and c_0, each [numLayers, batch, hidden_size].
 * @param [in] batchSizesOptional: must be nullptr. Packed sequences are refused, not ignored.
 * @param [in] hasBias: whether params carries the two bias tensors per layer.
 * @param [in] numLayers: number of stacked layers, >= 1.
 * @param [in] dropout: must be 0. Inter-layer dropout is refused, not ignored.
 * @param [in] train: reserved; the archive outputs are written either way.
 * @param [in] bidirectional: must be false. Refused, not ignored.
 * @param [in] batchFirst: whether input and output put batch on the first axis.
 * @param [out] output: the last layer's output sequence, shaped like input but with hidden_size.
 * @param [out] hy: final hidden state per layer, [numLayers, batch, hidden_size].
 * @param [out] cy: final cell state per layer, [numLayers, batch, hidden_size].
 * @param [out] iOut, jOut, fOut, oOut: post-activation gate archives, numLayers tensors of
 *   [time_step, batch, hidden_size] each. Gate j is the cell-input gate.
 * @param [out] hOut, cOut: per-step hidden and cell states, same shapes.
 * @param [out] tanhCOut: tanh(c_t) per step, same shape.
 * @param [out] workspaceSize: bytes of device workspace the caller must allocate.
 * @param [out] executor: the op executor carrying the planned execution.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnLstmV2GetWorkspaceSize(const aclTensor* input, const aclTensorList* params,
                                                  const aclTensorList* hx, const aclTensor* batchSizesOptional,
                                                  bool hasBias, int64_t numLayers, double dropout, bool train,
                                                  bool bidirectional, bool batchFirst, aclTensor* output, aclTensor* hy,
                                                  aclTensor* cy, aclTensorList* iOut, aclTensorList* jOut,
                                                  aclTensorList* fOut, aclTensorList* oOut, aclTensorList* hOut,
                                                  aclTensorList* cOut, aclTensorList* tanhCOut, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor);

/**
 * @brief aclnnLstmV2's second-phase interface: runs the planned execution.
 * @param [in] workspace: device workspace of at least the size the first phase reported.
 * @param [in] workspaceSize: that size.
 * @param [in] executor: the executor the first phase produced.
 * @param [in] stream: acl stream.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnLstmV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_LSTM_V2_H_
