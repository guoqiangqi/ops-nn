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
 * \file foreach_pow_scalar_and_tensor_storage_base.h
 * \brief Shared helper: round the scalar base to the exponent tensor's storage dtype.
 *
 * torch wraps a scalar operand into the tensor dtype before pow, so the base must be
 * rounded to the storage dtype (e.g. fp16/bf16 3.4028235e38 -> inf) before it is used
 * as the log/exp multiplier. The bf16 rounding is done with bit manipulation because
 * some AscendC backends do not support a float -> bfloat16_t type cast.
 */

#ifndef FOREACH_POW_SCALAR_AND_TENSOR_STORAGE_BASE_H
#define FOREACH_POW_SCALAR_AND_TENSOR_STORAGE_BASE_H

#include "kernel_operator.h"

namespace NsForeachPowScalarAndTensorStorage {
using namespace AscendC;

__aicore__ inline float RoundToBf16(float value)
{
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) != 0x7F800000u) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
    }
    bits &= 0xFFFF0000u;
    float rounded;
    __builtin_memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

template <typename T>
__aicore__ inline float StorageBase(float base)
{
    if constexpr (IsSameType<T, half>::value) {
        return static_cast<float>(static_cast<half>(base));
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        return RoundToBf16(base);
    } else {
        return base;
    }
}

} // namespace NsForeachPowScalarAndTensorStorage

#endif // FOREACH_POW_SCALAR_AND_TENSOR_STORAGE_BASE_H
