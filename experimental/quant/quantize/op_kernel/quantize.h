/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize.h
 * \brief Quantize kernel base + per-tensor / per-channel impl, ascend910b (DAV_2201) standard model.
 *
 * y = saturate_cast_to(DTYPE_Y)( round_to_nearest( x / scale + zero_point ) )
 * fixed modes: div + round-to-nearest(rint) + no-sqrt.
 *
 * Unified fp32 compute path (avoids the dtype cartesian blow-up):
 *   x(DTYPE_X)   -> fp32 (Cast, or direct when already fp32)
 *   scale        -> fp32 scalar (per row), broadcast into a buffer, true Div
 *   zero_point   -> fp32 scalar (per row), Adds  (skipped when absent)
 *   fp32         -> DTYPE_Y with round-to-nearest + saturation (CastOut ladder)
 */

#ifndef QUANTIZE_KERNEL_H
#define QUANTIZE_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace QuantizeOp {
using namespace AscendC;

// T = x dtype, S = scales dtype, Z = zero_points dtype, Y = y dtype
template <typename T, typename S, typename Z, typename Y>
class QuantizeBase {
public:
    __aicore__ inline QuantizeBase() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints, GM_ADDR y,
                                const QuantizeTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();
        tiling_ = *tilingData;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(scales));
        if (tiling_.hasZeroPoint != 0) {
            offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Z*>(zeroPoints));
        }
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Y*>(y));

        int64_t baseLen = tiling_.baseLen;
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, baseLen * sizeof(T));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, baseLen * sizeof(Y));
        pipe_.InitBuffer(calcBuf_, baseLen * sizeof(float));
        pipe_.InitBuffer(scaleBuf_, baseLen * sizeof(float));
    }

protected:
    __aicore__ inline float ScaleToFp32(S v)
    {
        if constexpr (IsSameType<S, bfloat16_t>::value) {
            return ToFloat(v);
        } else {
            return static_cast<float>(v);
        }
    }

    __aicore__ inline float OffsetToFp32(Z v)
    {
        if constexpr (IsSameType<Z, bfloat16_t>::value) {
            return ToFloat(v);
        } else {
            return static_cast<float>(v);
        }
    }

    // fp32 -> Y with round-to-nearest (rint) + saturation, in place on fpLocal.
    __aicore__ inline void CastOut(LocalTensor<Y>& outLocal, LocalTensor<float>& fpLocal, int64_t count)
    {
        if constexpr (IsSameType<Y, int32_t>::value) {
            Cast(outLocal, fpLocal, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
        } else {
            // int8_t / uint8_t : fp32 -> int32(rint) -> half -> int8/uint8(rint, saturating)
            Cast(fpLocal.ReinterpretCast<int32_t>(), fpLocal, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            SetDeqScale(static_cast<half>(1.0f));
            PipeBarrier<PIPE_V>();
            Cast(fpLocal.ReinterpretCast<half>(), fpLocal.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Cast(outLocal, fpLocal.ReinterpretCast<half>(), RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
        }
    }

    // process one contiguous tile [off, off+count) with a scalar scale/offset (fp32)
    __aicore__ inline void ProcessOneTile(int64_t off, int64_t count, float scaleF, float offsetF)
    {
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
        DataCopyExtParams copyInParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm_[off], copyInParams, padParams);
        inQueueX_.EnQue(xLocal);
        xLocal = inQueueX_.DeQue<T>();

        LocalTensor<Y> outLocal = outQueueY_.AllocTensor<Y>();
        LocalTensor<float> calc = calcBuf_.Get<float>();
        LocalTensor<float> sbuf = scaleBuf_.Get<float>();

        Duplicate(sbuf, scaleF, count);
        PipeBarrier<PIPE_V>();
        if constexpr (IsSameType<T, float>::value) {
            Div(calc, xLocal, sbuf, count);
            PipeBarrier<PIPE_V>();
        } else {
            Cast(calc, xLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Div(calc, calc, sbuf, count);
            PipeBarrier<PIPE_V>();
        }
        if (tiling_.hasZeroPoint != 0) {
            Adds(calc, calc, offsetF, count);
            PipeBarrier<PIPE_V>();
        }
        CastOut(outLocal, calc, count);

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(outLocal);
        outLocal = outQueueY_.DeQue<Y>();
        DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(count * sizeof(Y)), 0, 0, 0};
        DataCopyPad(yGm_[off], outLocal, copyOutParams);
        outQueueY_.FreeTensor(outLocal);
    }

    static constexpr int32_t BUFFER_NUM = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<S> scaleGm_;
    GlobalTensor<Z> offsetGm_;
    GlobalTensor<Y> yGm_;
    QuantizeTilingData tiling_;
    int32_t blockIdx_ = 0;
};

template <typename T, typename S, typename Z, typename Y>
class QuantizePerTensor : public QuantizeBase<T, S, Z, Y> {
public:
    __aicore__ inline QuantizePerTensor() {}

    __aicore__ inline void Process()
    {
        if (static_cast<uint32_t>(this->blockIdx_) >= this->tiling_.numCore) {
            return;
        }
        int64_t blockFactor = this->tiling_.blockFactor;
        int64_t myCount = (static_cast<uint32_t>(this->blockIdx_) == this->tiling_.numCore - 1) ?
                              this->tiling_.blockTailFactor :
                              blockFactor;
        if (myCount <= 0) {
            return;
        }
        int64_t gmOffset = static_cast<int64_t>(this->blockIdx_) * blockFactor;

        float scaleF = this->ScaleToFp32(this->scaleGm_.GetValue(0));
        float offsetF = 0.0f;
        if (this->tiling_.hasZeroPoint != 0) {
            offsetF = this->OffsetToFp32(this->offsetGm_.GetValue(0));
        }

        int64_t baseLen = this->tiling_.baseLen;
        int64_t loopNum = myCount / baseLen;
        int64_t loopTail = myCount % baseLen;
        for (int64_t i = 0; i < loopNum; ++i) {
            this->ProcessOneTile(gmOffset + i * baseLen, baseLen, scaleF, offsetF);
        }
        if (loopTail != 0) {
            this->ProcessOneTile(gmOffset + loopNum * baseLen, loopTail, scaleF, offsetF);
        }
    }
};

template <typename T, typename S, typename Z, typename Y>
class QuantizePerChannel : public QuantizeBase<T, S, Z, Y> {
public:
    __aicore__ inline QuantizePerChannel() {}

    __aicore__ inline void Process()
    {
        if (static_cast<uint32_t>(this->blockIdx_) >= this->tiling_.numCore) {
            return;
        }
        int64_t blockFactor = this->tiling_.blockFactor;
        int64_t myRows = (static_cast<uint32_t>(this->blockIdx_) == this->tiling_.numCore - 1) ?
                             this->tiling_.blockTailFactor :
                             blockFactor;
        if (myRows <= 0) {
            return;
        }
        int64_t rowStart = static_cast<int64_t>(this->blockIdx_) * blockFactor;
        int64_t channelNum = this->tiling_.channelNum;
        int64_t rowLen = this->tiling_.rowLen;
        int64_t baseLen = this->tiling_.baseLen;

        for (int64_t k = 0; k < myRows; ++k) {
            int64_t r = rowStart + k;
            int64_t channel = (channelNum > 0) ? (r % channelNum) : 0;
            float scaleF = this->ScaleToFp32(this->scaleGm_.GetValue(channel));
            float offsetF = 0.0f;
            if (this->tiling_.hasZeroPoint != 0) {
                offsetF = this->OffsetToFp32(this->offsetGm_.GetValue(channel));
            }

            int64_t base = r * rowLen;
            int64_t loopNum = rowLen / baseLen;
            int64_t loopTail = rowLen % baseLen;
            for (int64_t i = 0; i < loopNum; ++i) {
                this->ProcessOneTile(base + i * baseLen, baseLen, scaleF, offsetF);
            }
            if (loopTail != 0) {
                this->ProcessOneTile(base + loopNum * baseLen, loopTail, scaleF, offsetF);
            }
        }
    }
};

} // namespace QuantizeOp

#endif // QUANTIZE_KERNEL_H
