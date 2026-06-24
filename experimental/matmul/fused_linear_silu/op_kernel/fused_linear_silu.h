/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FUSED_LINEAR_SILU_KERNEL_H_
#define FUSED_LINEAR_SILU_KERNEL_H_

#include "kernel_operator.h"
#include "fused_linear_silu_tiling_data.h"

namespace FusedLinearSiluKernel {

using namespace AscendC;

constexpr uint32_t kMaskLenB32 = 64;
constexpr uint32_t kBlkStride = 1;
constexpr uint32_t kRepStride = 8;

template <typename T>
class Kernel {
public:
    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR weight,
        GM_ADDR bias,
        GM_ADDR y,
        GM_ADDR,
        const FusedLinearSiluTilingData *tiling,
        TPipe *pipe)
    {
        tiling_ = tiling;
        blockIdx_ = GetBlockIdx();
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight));
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(bias));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
        uint32_t k = tiling_->params.k;
        pipe->InitBuffer(xBuf_, k * sizeof(T));
        pipe->InitBuffer(wBuf_, k * sizeof(T));
        pipe->InitBuffer(xFp32Buf_, k * sizeof(float));
        pipe->InitBuffer(wFp32Buf_, k * sizeof(float));
        pipe->InitBuffer(prodBuf_, k * sizeof(float));
        pipe->InitBuffer(reduceBuf_, kMaskLenB32 * sizeof(float));
        pipe->InitBuffer(scalarBuf_, 32);
        pipe->InitBuffer(tmpBuf_, 32);
        pipe->InitBuffer(scalarBf16Buf_, 32);
    }

    __aicore__ inline void Process()
    {
        uint32_t coreNum = tiling_->params.usedCoreNum;
        for (uint32_t index = blockIdx_; index < tiling_->params.totalBlocks; index += coreNum) {
            ComputeOne(index);
        }
    }

private:
    __aicore__ inline void ComputeOne(uint32_t index)
    {
        uint32_t row = index / tiling_->params.n;
        uint32_t col = index % tiling_->params.n;
        uint64_t xOffset = static_cast<uint64_t>(row) * tiling_->params.k;
        uint64_t wOffset = static_cast<uint64_t>(col) * tiling_->params.k;

        LocalTensor<T> xLocal = xBuf_.Get<T>();
        LocalTensor<T> wLocal = wBuf_.Get<T>();
        LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
        LocalTensor<float> wFp32 = wFp32Buf_.Get<float>();
        LocalTensor<float> prod = prodBuf_.Get<float>();
        LocalTensor<float> reduce = reduceBuf_.Get<float>();
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<T> scalarBf16 = scalarBf16Buf_.Get<T>();

        DataCopy(xLocal, x_[xOffset], tiling_->params.k);
        DataCopy(wLocal, weight_[wOffset], tiling_->params.k);
        PipeBarrier<PIPE_ALL>();

        Cast(xFp32, xLocal, RoundMode::CAST_NONE, tiling_->params.k);
        Cast(wFp32, wLocal, RoundMode::CAST_NONE, tiling_->params.k);
        PipeBarrier<PIPE_V>();
        Mul(prod, xFp32, wFp32, tiling_->params.k);
        PipeBarrier<PIPE_V>();

        uint32_t repeatTimes = tiling_->params.k / kMaskLenB32;
        WholeReduceSum(reduce, prod, kMaskLenB32, repeatTimes, kBlkStride, kBlkStride, kRepStride);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scalar, reduce, repeatTimes, 1, kBlkStride, kBlkStride, kRepStride);
        PipeBarrier<PIPE_V>();

        scalarBf16.SetValue(0, bias_.GetValue(col));
        Cast(tmp, scalarBf16, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_V>();
        Add(scalar, scalar, tmp, 1);
        PipeBarrier<PIPE_V>();
        Silu(scalar, tmp);
        PipeBarrier<PIPE_V>();
        Cast(scalarBf16, scalar, RoundMode::CAST_RINT, 1);
        PipeBarrier<PIPE_V>();
        y_.SetValue(static_cast<uint64_t>(row) * tiling_->params.n + col, scalarBf16.GetValue(0));
    }

    __aicore__ inline void Silu(LocalTensor<float> value, LocalTensor<float> tmp)
    {
        Muls(tmp, value, -1.0f, 1);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, 1);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, 1);
        PipeBarrier<PIPE_V>();
        Div(value, value, tmp, 1);
    }

    GlobalTensor<T> x_;
    GlobalTensor<T> weight_;
    GlobalTensor<T> bias_;
    GlobalTensor<T> y_;
    TBuf<QuePosition::VECCALC> xBuf_;
    TBuf<QuePosition::VECCALC> wBuf_;
    TBuf<QuePosition::VECCALC> xFp32Buf_;
    TBuf<QuePosition::VECCALC> wFp32Buf_;
    TBuf<QuePosition::VECCALC> prodBuf_;
    TBuf<QuePosition::VECCALC> reduceBuf_;
    TBuf<QuePosition::VECCALC> scalarBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> scalarBf16Buf_;
    const FusedLinearSiluTilingData *tiling_ = nullptr;
    uint32_t blockIdx_ = 0;
};

} // namespace FusedLinearSiluKernel

#endif // FUSED_LINEAR_SILU_KERNEL_H_
