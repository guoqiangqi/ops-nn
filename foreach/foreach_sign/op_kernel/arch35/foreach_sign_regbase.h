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
 *        FP16/FP32/INT64 use the native Sign API; INT8/UINT8 use an exact FP16 hop;
 *        INT32/BF16 use exact FP32 widening. The two scratch buffers keep src/dst disjoint and aligned.
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachSign {
using namespace AscendC;

template <typename T>
struct SignPolicy {
    static constexpr uint32_t kExtraFloatBuffers = (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value ||
                                                    IsSameType<T, int32_t>::value || IsSameType<T, bfloat16_t>::value) ?
                                                       2U :
                                                       0U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        if constexpr (IsSameType<T, float>::value || IsSameType<T, half>::value || IsSameType<T, int64_t>::value) {
            Sign(output, input, dataCount);
        }
    }

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, LocalTensor<float> srcFloat,
                                      LocalTensor<float> dstFloat, uint32_t dataCount)
    {
        if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value) {
            LocalTensor<half> srcHalf = srcFloat.template ReinterpretCast<half>();
            LocalTensor<half> dstHalf = dstFloat.template ReinterpretCast<half>();
            Cast(srcHalf, input, RoundMode::CAST_NONE, dataCount);
            Sign(dstHalf, srcHalf, dataCount);
            Cast(output, dstHalf, RoundMode::CAST_RINT, dataCount);
        } else {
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
