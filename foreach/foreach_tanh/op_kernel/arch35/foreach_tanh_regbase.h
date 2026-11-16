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
 * \file foreach_tanh_regbase.h
 * \brief Compute policy for ForeachTanh on Ascend950.
 *        FP32 uses the native Tanh API; FP16/BF16 promote to FP32 explicitly with two scratch buffers.
 */

#ifndef FOREACH_TANH_REGBASE_H
#define FOREACH_TANH_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachTanh {
using namespace AscendC;

template <typename T>
struct TanhPolicy {
    static constexpr uint32_t kExtraFloatBuffers = (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) ?
                                                       2U :
                                                       0U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        Tanh(output, input, dataCount);
    }

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, LocalTensor<float> srcFloat,
                                      LocalTensor<float> dstFloat, uint32_t dataCount)
    {
        Cast(srcFloat, input, RoundMode::CAST_NONE, dataCount);
        Tanh(dstFloat, srcFloat, dataCount);
        Cast(output, dstFloat, RoundMode::CAST_RINT, dataCount);
    }
};

template <typename T, typename Tiling>
using ForeachTanhRegbase = ForeachFlatRegbase::FlatUnaryKernel<T, T, Tiling, TanhPolicy<T>>;
} // namespace ForeachTanh

#endif // FOREACH_TANH_REGBASE_H
