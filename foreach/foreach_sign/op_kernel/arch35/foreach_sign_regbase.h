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
 * \brief RegBase (vector) kernel implementation for foreach_sign
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachSign {
using namespace AscendC;

template <typename T, typename Tiling>
class ForeachSignRegbase : public ForeachRegbaseUnary<T, Tiling, ForeachSignRegbase<T, Tiling>> {
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachSignRegbase<T, Tiling>>;
    using Base::Process;

    __aicore__ inline ForeachSignRegbase() : Base(*this) {}

    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData,
                                TPipe* tPipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, tPipe);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, int8_t>::value) {
            constexpr uint32_t castBytes = IsSameType<T, bfloat16_t>::value ? sizeof(float) : sizeof(half);
            tPipe->InitBuffer(castBuf_, static_cast<int32_t>(tilingData->inputsTensorUbSize * castBytes));
        }
    }

    __aicore__ inline void Compute(LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t dataCount)
    {
        const uint32_t count = static_cast<uint32_t>(dataCount);
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            // bf16 is not covered by the vector Sign static_assert: promote to fp32.
            LocalTensor<float> castLocal = castBuf_.template Get<float>();
            Cast(castLocal, inLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Sign<float, false>(castLocal, castLocal, count);
            PipeBarrier<PIPE_V>();
            Cast(outLocal, castLocal, RoundMode::CAST_RINT, count);
        } else if constexpr (IsSameType<T, int8_t>::value) {
            // int8 is not covered by the vector Sign static_assert: promote to fp16.
            LocalTensor<half> castLocal = castBuf_.template Get<half>();
            Cast(castLocal, inLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Sign<half, false>(castLocal, castLocal, count);
            PipeBarrier<PIPE_V>();
            Cast(outLocal, castLocal, RoundMode::CAST_RINT, count);
        } else if constexpr (IsSameType<T, int32_t>::value) {
            // For integers sign(x) == clamp(x, -1, 1); no temporary buffer needed.
            Maxs(inLocal, inLocal, static_cast<int32_t>(-1), dataCount);
            PipeBarrier<PIPE_V>();
            Mins(outLocal, inLocal, static_cast<int32_t>(1), dataCount);
        } else {
            // float / half / int64 are natively supported by the vector Sign implementation.
            Sign<T, false>(outLocal, inLocal, count);
        }
    }

private:
    TBuf<TPosition::VECCALC> castBuf_;
};

} // namespace ForeachSign

#endif // FOREACH_SIGN_REGBASE_H
