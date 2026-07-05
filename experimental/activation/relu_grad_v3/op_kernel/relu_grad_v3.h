/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_RELU_GRAD_V3_H_
#define EXPERIMENTAL_ACTIVATION_RELU_GRAD_V3_H_

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_grad_v3_tiling_data.h"
#include "relu_grad_v3_tiling_key.h"

namespace NsReluGradV3 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t DATA_COPY_ALIGN_BYTES = 32;

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    if (align == 0) {
        return value;
    }
    if (align < 0) {
        return value;
    }
    int64_t remainder = value % align;
    if (remainder == 0) {
        return value;
    }
    return value + align - remainder;
}

template <typename T, typename Derived>
class KernelReluGradBase {
public:
    __aicore__ inline KernelReluGradBase() = default;

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV3TilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        InitGlobalTensors(gradients, features, backprops, tilingData);
        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
        static_cast<Derived*>(this)->InitExtraBuffers();
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        Derived* derived = static_cast<Derived*>(this);
        int64_t alignNum = derived->GetAlignNum();
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t paddedLength = AlignUp(validLength, alignNum);
            CopyIn(i, validLength, paddedLength);
            derived->Compute(derived->GetComputeLength(validLength, paddedLength));
            CopyOut(i, validLength);
        }
    }

    __aicore__ inline int64_t GetAlignNum() const { return DATA_COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T)); }

    // Default: vectorized kernels process the full aligned tile for Compare/Select granularity.
    // KernelReluGradScalar overrides this to process only valid elements (no padding needed).
    __aicore__ inline int64_t GetComputeLength(int64_t validLength, int64_t paddedLength) const
    {
        (void)validLength;
        (void)paddedLength;
        return this->tileLength_;
    }

protected:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t paddedLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(paddedLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

    __aicore__ inline void FinishCompute(LocalTensor<T> backpropsLocal, LocalTensor<T> gradientsLocal,
                                         LocalTensor<T> featuresLocal)
    {
        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

protected:
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;

private:
    __aicore__ inline void InitGlobalTensors(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                             const ReluGradV3TilingData* tilingData)
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t offset = 0;
        int64_t blockSize = tilingData->tailLength;
        if (blockIdx < tilingData->formerNum) {
            offset = tilingData->formerLength * blockIdx;
            blockSize = tilingData->formerLength;
        } else {
            offset = tilingData->formerLength * tilingData->formerNum;
        }

        blockLength_ = blockSize;
        gradientsGm_.SetGlobalBuffer((__gm__ T*)gradients + offset, blockSize);
        featuresGm_.SetGlobalBuffer((__gm__ T*)features + offset, blockSize);
        backpropsGm_.SetGlobalBuffer((__gm__ T*)backprops + offset, blockSize);
    }

protected:
    TPipe* pipe_ = nullptr;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

// Scalar path: int8 / uint8 / int32 / int64 / double.
// (float / half / bfloat16 use the vectorized Compare+Select paths below.)
template <typename T>
class KernelReluGradScalar : public KernelReluGradBase<T, KernelReluGradScalar<T>> {
public:
    __aicore__ inline KernelReluGradScalar() = default;

    __aicore__ inline void InitExtraBuffers() {}

    // Scalar path only processes valid elements (no alignment padding required).
    __aicore__ inline int64_t GetComputeLength(int64_t validLength, int64_t paddedLength) const
    {
        (void)paddedLength;
        return validLength;
    }

    __aicore__ inline void Compute(int64_t validLength)
    {
        LocalTensor<T> gradientsLocal = this->inQueueGradients_.template DeQue<T>();
        LocalTensor<T> featuresLocal = this->inQueueFeatures_.template DeQue<T>();
        LocalTensor<T> backpropsLocal = this->outQueueBackprops_.template AllocTensor<T>();

        if constexpr (std::is_same_v<T, double>) {
            // AICore has no fp64 arithmetic. Evaluate (feature > 0) purely on the int64 bit pattern:
            //   feature > 0  <=>  signed bits > 0  AND  feature is not NaN.
            // NaN -> 0 (matches TBE: backprops = gradients * 1(features > 0)).
            LocalTensor<int64_t> featBits = featuresLocal.template ReinterpretCast<int64_t>();
            LocalTensor<int64_t> gradBits = gradientsLocal.template ReinterpretCast<int64_t>();
            LocalTensor<int64_t> outBits = backpropsLocal.template ReinterpretCast<int64_t>();
            constexpr int64_t MAG_MASK = 0x7FFFFFFFFFFFFFFFLL;
            constexpr int64_t INF_BITS = 0x7FF0000000000000LL; // |bits| > INF_BITS => NaN
            for (int64_t idx = 0; idx < validLength; ++idx) {
                int64_t bits = featBits.GetValue(idx);
                int64_t mag = bits & MAG_MASK;
                bool keepGradient = (bits > 0) && (mag <= INF_BITS); // positive finite/inf, not NaN
                outBits.SetValue(idx, keepGradient ? gradBits.GetValue(idx) : static_cast<int64_t>(0));
            }
        } else {
            for (int64_t idx = 0; idx < validLength; ++idx) {
                T featureValue = featuresLocal.GetValue(idx);
                bool keepGradient = featureValue > static_cast<T>(0);
                backpropsLocal.SetValue(idx, keepGradient ? gradientsLocal.GetValue(idx) : static_cast<T>(0));
            }
        }

        this->FinishCompute(backpropsLocal, gradientsLocal, featuresLocal);
    }
};

// Vectorized path for float: Compare(feature > 0) -> mask, Select(grad, 0).
// NaN -> 0 because (NaN > 0) is false, matching TBE semantics.
template <typename T>
class KernelReluGradVec : public KernelReluGradBase<T, KernelReluGradVec<T>> {
public:
    __aicore__ inline KernelReluGradVec() = default;

    __aicore__ inline void InitExtraBuffers()
    {
        this->pipe_->InitBuffer(zeroBuf_, this->tileLength_ * sizeof(T));
        this->pipe_->InitBuffer(maskBuf_, this->tileLength_ * sizeof(uint8_t));
        LocalTensor<T> zero = zeroBuf_.template Get<T>();
        Duplicate(zero, static_cast<T>(0), static_cast<int32_t>(this->tileLength_));
    }

    __aicore__ inline void Compute(int64_t computeLength)
    {
        LocalTensor<T> gradientsLocal = this->inQueueGradients_.template DeQue<T>();
        LocalTensor<T> featuresLocal = this->inQueueFeatures_.template DeQue<T>();
        LocalTensor<T> backpropsLocal = this->outQueueBackprops_.template AllocTensor<T>();
        LocalTensor<T> zero = zeroBuf_.template Get<T>();
        LocalTensor<uint8_t> mask = maskBuf_.template Get<uint8_t>();

        Compare(mask, featuresLocal, zero, CMPMODE::GT, static_cast<int32_t>(computeLength));
        PipeBarrier<PIPE_V>();
        Select(backpropsLocal, mask, gradientsLocal, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE,
               static_cast<int32_t>(computeLength));
        this->FinishCompute(backpropsLocal, gradientsLocal, featuresLocal);
    }

private:
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
};

// Vectorized cast path: cast T -> ComputeT, Compare+Select in ComputeT, cast back.
//   half / bfloat16  -> ComputeT = float  (Compare on half is unreliable on some arch)
//   int8  / uint8    -> ComputeT = half   (int8/uint8 lack native Compare; exact in half)
template <typename T, typename ComputeT>
class KernelReluGradCastVec : public KernelReluGradBase<T, KernelReluGradCastVec<T, ComputeT>> {
public:
    __aicore__ inline KernelReluGradCastVec() = default;

    __aicore__ inline void InitExtraBuffers()
    {
        this->pipe_->InitBuffer(gradCpBuf_, this->tileLength_ * sizeof(ComputeT));
        this->pipe_->InitBuffer(featCpBuf_, this->tileLength_ * sizeof(ComputeT));
        this->pipe_->InitBuffer(outCpBuf_, this->tileLength_ * sizeof(ComputeT));
        this->pipe_->InitBuffer(zeroBuf_, this->tileLength_ * sizeof(ComputeT));
        this->pipe_->InitBuffer(maskBuf_, this->tileLength_ * sizeof(uint8_t));
        LocalTensor<ComputeT> zero = zeroBuf_.template Get<ComputeT>();
        Duplicate(zero, static_cast<ComputeT>(0), static_cast<int32_t>(this->tileLength_));
    }

    __aicore__ inline void Compute(int64_t computeLength)
    {
        LocalTensor<T> gradientsLocal = this->inQueueGradients_.template DeQue<T>();
        LocalTensor<T> featuresLocal = this->inQueueFeatures_.template DeQue<T>();
        LocalTensor<T> backpropsLocal = this->outQueueBackprops_.template AllocTensor<T>();
        LocalTensor<ComputeT> gradCp = gradCpBuf_.template Get<ComputeT>();
        LocalTensor<ComputeT> featCp = featCpBuf_.template Get<ComputeT>();
        LocalTensor<ComputeT> outCp = outCpBuf_.template Get<ComputeT>();
        LocalTensor<ComputeT> zero = zeroBuf_.template Get<ComputeT>();
        LocalTensor<uint8_t> mask = maskBuf_.template Get<uint8_t>();
        int32_t n = static_cast<int32_t>(computeLength);

        Cast(gradCp, gradientsLocal, RoundMode::CAST_NONE, n);
        Cast(featCp, featuresLocal, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Compare(mask, featCp, zero, CMPMODE::GT, n);
        PipeBarrier<PIPE_V>();
        Select(outCp, mask, gradCp, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Cast(backpropsLocal, outCp, RoundMode::CAST_ROUND, n);
        this->FinishCompute(backpropsLocal, gradientsLocal, featuresLocal);
    }

private:
    TBuf<TPosition::VECCALC> gradCpBuf_;
    TBuf<TPosition::VECCALC> featCpBuf_;
    TBuf<TPosition::VECCALC> outCpBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
};

// Vectorized path for int32: Compare/Select do not support int32 on this arch, so mirror TBE:
//   mask = (feature_fp32 > 0) ; mult{0,1}_int32 = cast(select(mask,1,0)) ; out = grad_int32 * mult.
// The multiply is by exactly 0 or 1, so the int32 gradient value is preserved bit-exactly.
template <typename T>
class KernelReluGradInt32 : public KernelReluGradBase<T, KernelReluGradInt32<T>> {
public:
    __aicore__ inline KernelReluGradInt32() = default;

    __aicore__ inline void InitExtraBuffers()
    {
        this->pipe_->InitBuffer(featFp32Buf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(multFp32Buf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(oneBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(zeroBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(multIntBuf_, this->tileLength_ * sizeof(int32_t));
        this->pipe_->InitBuffer(maskBuf_, this->tileLength_ * sizeof(uint8_t));
        LocalTensor<float> one = oneBuf_.template Get<float>();
        LocalTensor<float> zero = zeroBuf_.template Get<float>();
        Duplicate(one, 1.0f, static_cast<int32_t>(this->tileLength_));
        Duplicate(zero, 0.0f, static_cast<int32_t>(this->tileLength_));
    }

    __aicore__ inline void Compute(int64_t computeLength)
    {
        LocalTensor<T> gradientsLocal = this->inQueueGradients_.template DeQue<T>();
        LocalTensor<T> featuresLocal = this->inQueueFeatures_.template DeQue<T>();
        LocalTensor<T> backpropsLocal = this->outQueueBackprops_.template AllocTensor<T>();
        LocalTensor<float> featFp32 = featFp32Buf_.template Get<float>();
        LocalTensor<float> multFp32 = multFp32Buf_.template Get<float>();
        LocalTensor<float> one = oneBuf_.template Get<float>();
        LocalTensor<float> zero = zeroBuf_.template Get<float>();
        LocalTensor<int32_t> multInt = multIntBuf_.template Get<int32_t>();
        LocalTensor<uint8_t> mask = maskBuf_.template Get<uint8_t>();
        int32_t n = static_cast<int32_t>(computeLength);

        Cast(featFp32, featuresLocal, RoundMode::CAST_RINT, n); // int32 -> fp32 (sign preserved)
        PipeBarrier<PIPE_V>();
        Compare(mask, featFp32, zero, CMPMODE::GT, n);
        PipeBarrier<PIPE_V>();
        Select(multFp32, mask, one, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, n); // {1.0, 0.0}
        PipeBarrier<PIPE_V>();
        Cast(multInt, multFp32, RoundMode::CAST_RINT, n); // {1, 0} int32 (exact)
        PipeBarrier<PIPE_V>();
        Mul(backpropsLocal, gradientsLocal, multInt, n); // grad * {0,1}, exact
        this->FinishCompute(backpropsLocal, gradientsLocal, featuresLocal);
    }

private:
    TBuf<TPosition::VECCALC> featFp32Buf_;
    TBuf<TPosition::VECCALC> multFp32Buf_;
    TBuf<TPosition::VECCALC> oneBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> multIntBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
};

// Vectorized path for int8 / uint8: 1-byte types lack native Compare/Select. half-domain compute
// is unreliable on this arch (half Compare), and int8<->int16 Cast is unsupported on CANN 9.0.0.
// So cast in two steps int8 -> half -> float, do Compare+Select in fp32 (reliable, exact for the
// int8/uint8 value range), then cast back float -> half -> int8.
template <typename T>
class KernelReluGradInt8Vec : public KernelReluGradBase<T, KernelReluGradInt8Vec<T>> {
public:
    __aicore__ inline KernelReluGradInt8Vec() = default;

    __aicore__ inline void InitExtraBuffers()
    {
        this->pipe_->InitBuffer(featHalfBuf_, this->tileLength_ * sizeof(half));
        this->pipe_->InitBuffer(gradHalfBuf_, this->tileLength_ * sizeof(half));
        this->pipe_->InitBuffer(featFpBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(gradFpBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(outFpBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(zeroFpBuf_, this->tileLength_ * sizeof(float));
        this->pipe_->InitBuffer(maskBuf_, this->tileLength_ * sizeof(uint8_t));
        LocalTensor<float> zero = zeroFpBuf_.template Get<float>();
        Duplicate(zero, 0.0f, static_cast<int32_t>(this->tileLength_));
    }

    __aicore__ inline void Compute(int64_t computeLength)
    {
        LocalTensor<T> gradientsLocal = this->inQueueGradients_.template DeQue<T>();
        LocalTensor<T> featuresLocal = this->inQueueFeatures_.template DeQue<T>();
        LocalTensor<T> backpropsLocal = this->outQueueBackprops_.template AllocTensor<T>();
        LocalTensor<half> featHalf = featHalfBuf_.template Get<half>();
        LocalTensor<half> gradHalf = gradHalfBuf_.template Get<half>();
        LocalTensor<float> featFp = featFpBuf_.template Get<float>();
        LocalTensor<float> gradFp = gradFpBuf_.template Get<float>();
        LocalTensor<float> outFp = outFpBuf_.template Get<float>();
        LocalTensor<float> zero = zeroFpBuf_.template Get<float>();
        LocalTensor<uint8_t> mask = maskBuf_.template Get<uint8_t>();
        int32_t n = static_cast<int32_t>(computeLength);

        Cast(featHalf, featuresLocal, RoundMode::CAST_NONE, n); // int8 -> half
        Cast(gradHalf, gradientsLocal, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(featFp, featHalf, RoundMode::CAST_NONE, n); // half -> fp32
        Cast(gradFp, gradHalf, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Compare(mask, featFp, zero, CMPMODE::GT, n); // fp32 compare (reliable)
        PipeBarrier<PIPE_V>();
        Select(outFp, mask, gradFp, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Cast(featHalf, outFp, RoundMode::CAST_RINT, n); // fp32 -> half (reuse featHalf)
        PipeBarrier<PIPE_V>();
        Cast(backpropsLocal, featHalf, RoundMode::CAST_RINT, n); // half -> int8
        this->FinishCompute(backpropsLocal, gradientsLocal, featuresLocal);
    }

private:
    TBuf<TPosition::VECCALC> featHalfBuf_;
    TBuf<TPosition::VECCALC> gradHalfBuf_;
    TBuf<TPosition::VECCALC> featFpBuf_;
    TBuf<TPosition::VECCALC> gradFpBuf_;
    TBuf<TPosition::VECCALC> outFpBuf_;
    TBuf<TPosition::VECCALC> zeroFpBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
};

} // namespace NsReluGradV3

#endif
