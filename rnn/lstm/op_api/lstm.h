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
 * \file lstm.h
 * \brief Level-0 wrapper for the Lstm operator (single layer, single direction).
 */
#ifndef OP_API_INC_LEVEL0_OP_LSTM_H_
#define OP_API_INC_LEVEL0_OP_LSTM_H_

#include "opdev/op_executor.h"

namespace l0op {

/* One Lstm node. `w` is the FUSED weight [I+H, 4H] with the input rows first and the hidden rows
 * already transposed; `b` is [4H]; `initH` and `initC` are [B, H]. The eight outputs, in order:
 * y, outputH, outputC, i, j, f, o, tanhc -- each [T, B, H].
 *
 * `direction` is passed through so a future reverse-direction kernel can be selected here without
 * changing the caller; the current kernel refuses anything but "UNIDIRECTIONAL" in tiling. */
const std::tuple<const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
                 const aclTensor*, const aclTensor*, const aclTensor*>
Lstm(const aclTensor* x, const aclTensor* w, const aclTensor* b, const aclTensor* initH, const aclTensor* initC,
     const aclTensor* seqLengthOptional, const char* direction, const char* gateOrder, aclTensor* yOut,
     aclTensor* outputHOut, aclTensor* outputCOut, aclTensor* iOut, aclTensor* jOut, aclTensor* fOut, aclTensor* oOut,
     aclTensor* tanhcOut, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_OP_LSTM_H_
