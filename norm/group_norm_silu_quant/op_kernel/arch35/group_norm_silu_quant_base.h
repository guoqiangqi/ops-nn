/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUP_NORM_SILU_QUANT_BASE_H_
#define GROUP_NORM_SILU_QUANT_BASE_H_

#include "kernel_operator.h"

namespace GroupNormSiluQuant {
using namespace AscendC;

constexpr int32_t BLOCK_SIZE = 32;

template <typename T>
class GroupNormSiluQuantBase
{
public:
    __aicore__ inline GroupNormSiluQuantBase(){};

protected:
    template <typename T1, typename T2>
    __aicore__ inline T1 CeilDiv(T1 a, T2 b)
    {
        if (b == 0) {
            return 0;
        }
        return (a + b - 1) / b;
    };

    __aicore__ inline RoundMode GetRoundMode()
    {
        return RoundMode::CAST_ROUND;
    };

    template <typename T1, bool isAlign = true>
    __aicore__ inline void CopyInData(
        const LocalTensor<T1>& dstUB, const GlobalTensor<T1>& srcGM, const int64_t dataCount)
    {
        if constexpr (isAlign) {
            DataCopy(dstUB, srcGM, dataCount);
        } else {
            DataCopyExtParams copyParams = {1, 0, 0, 0, 0};
            copyParams.blockLen = dataCount * sizeof(T1);
            DataCopyPadExtParams<T1> padParams = {false, 0, 0, 0};
            DataCopyPad(dstUB, srcGM, copyParams, padParams);
        }
    }

    template <typename T1, bool isAlign = true>
    __aicore__ inline void CopyOutData(
        const GlobalTensor<T1>& dstGM, const LocalTensor<T1>& srcUB, const int64_t dataCount)
    {
        if constexpr (isAlign) {
            DataCopy(dstGM, srcUB, dataCount);
        } else {
            DataCopyExtParams copyParams = {1, 0, 0, 0, 0};
            copyParams.blockLen = dataCount * sizeof(T1);
            DataCopyPad(dstGM, srcUB, copyParams);
        }
    }

    __aicore__ inline void CastFromF16ToI8(const AscendC::LocalTensor<int8_t> &out, const AscendC::LocalTensor<half> &in,
                                           half quantMin, uint32_t count)
    {
        Maxs(in, in, quantMin, count);
        AscendC::PipeBarrier<PIPE_V>();
        Mins(in, in, (half)127, count);
        AscendC::PipeBarrier<PIPE_V>();
        Cast(out, in, AscendC::RoundMode::CAST_RINT, count);
        AscendC::PipeBarrier<PIPE_V>();
    }
};

} // namespace GroupNormSiluQuant

#endif // GROUP_NORM_SILU_QUANT_BASE_H_
