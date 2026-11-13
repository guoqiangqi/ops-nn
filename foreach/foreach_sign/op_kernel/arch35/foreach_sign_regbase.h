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
 * \file foreach_sign_regbase.h
 * \brief Compute policy for ForeachSign on Ascend950.
 *        FP16/FP32 use the native Sign API; BF16/INT32/INT64 cast to an FP32 scratch;
 *        INT8/UINT8 take the arch22 FP16 hop. Two scratch regions keep src/dst disjoint.
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachSign {
using namespace AscendC;

template <typename T>
struct SignPolicy {
    static constexpr uint32_t kExtraFloatBuffers = (IsSameType<T, float>::value || IsSameType<T, half>::value) ? 0U :
                                                                                                                 2U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        Sign(output, input, dataCount);
    }

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, LocalTensor<float> scratch,
                                      uint32_t dataCount)
    {
        if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value) {
            LocalTensor<half> srcHalf = scratch.template ReinterpretCast<half>();
            LocalTensor<half> dstHalf = srcHalf[dataCount];
            Cast(srcHalf, input, RoundMode::CAST_NONE, dataCount);
            Sign(dstHalf, srcHalf, dataCount);
            Cast(output, dstHalf, RoundMode::CAST_RINT, dataCount);
        } else {
            LocalTensor<float> srcFloat = scratch;
            LocalTensor<float> dstFloat = srcFloat[dataCount];
            if constexpr (IsSameType<T, bfloat16_t>::value) {
                Cast(srcFloat, input, RoundMode::CAST_NONE, dataCount);
            } else {
                Cast(srcFloat, input, RoundMode::CAST_RINT, dataCount);
            }
            Sign(dstFloat, srcFloat, dataCount);
            Cast(output, dstFloat, RoundMode::CAST_RINT, dataCount);
        }
    }
};

template <typename T, typename Tiling>
using ForeachSignRegbase = ForeachFlatRegbase::FlatUnaryKernel<T, T, Tiling, SignPolicy<T>>;
} // namespace ForeachSign

#endif // FOREACH_SIGN_REGBASE_H
