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
 * \file lstm_grad.h
 * \brief Level-0 wrapper for the LstmGrad operator (single layer BPTT, single direction).
 */
#ifndef OP_API_INC_LEVEL0_OP_LSTM_GRAD_H_
#define OP_API_INC_LEVEL0_OP_LSTM_GRAD_H_

#include "opdev/op_executor.h"

namespace l0op {

/* One LstmGrad node. `w` is the FUSED weight [I+H, 4H]; `dwOut` has the same shape and `dbOut` is
 * [4H]. The archive planes h, c, i, j, f, o, tanhc are the Lstm node's outputs, unmodified.
 *
 * dwOut AND dbOut MUST ALREADY CONTAIN ZEROS: the kernel accumulates into them with a GM atomic add,
 * because the batch axis is the cluster axis and each cluster holds only a partial sum. The caller
 * establishes that by producing them from a zeroing op on the same aclTensor, which is what makes the
 * executor order the two nodes. */
const std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*> LstmGrad(
    const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH, const aclTensor* initC,
    const aclTensor* h, const aclTensor* c, const aclTensor* i, const aclTensor* j, const aclTensor* f,
    const aclTensor* o, const aclTensor* tanhc, const aclTensor* dy, const aclTensor* dh, const aclTensor* dc,
    const aclTensor* seqLengthOptional, const char* direction, const char* gateOrder, aclTensor* dwOut,
    aclTensor* dbOut, aclTensor* dxOut, aclTensor* dhPrevOut, aclTensor* dcPrevOut, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_OP_LSTM_GRAD_H_
