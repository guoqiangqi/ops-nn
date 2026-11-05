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
 * \file foreach_log1p.cpp
 * \brief
 */

#include "kernel_operator.h"

// op kernel building at build_out directory, it's not fully aligned with source code structure
// current op_kernel folder is absent in build_out directory, so the relative path to common has just one layer
#include "../foreach_utils/foreach_implict_output.h"

using namespace AscendC;
using namespace Common::OpKernel;

namespace {
constexpr uint32_t LOG1P_MASK_BUF_BYTES = 512;
constexpr uint32_t LOG1P_MAX_CHUNK = LOG1P_MASK_BUF_BYTES * 8;

// Compare/Select require count * sizeof(T) to be a multiple of 256 bytes.
__aicore__ inline uint32_t AlignUp(uint32_t v, uint32_t a) { return (v + a - 1U) / a * a; }
__aicore__ inline uint32_t AlignDown(uint32_t v, uint32_t a) { return v / a * a; }

template <typename T>
struct Log1pPolyTraits;
template <>
struct Log1pPolyTraits<float> {
    static constexpr int32_t kTerms = 5;
    static constexpr float kThr = 1.0f / 16.0f;
};
template <>
struct Log1pPolyTraits<half> {
    static constexpr int32_t kTerms = 9;
    static constexpr float kThr = 0.5f;
};

// log1p(x) = x - x^2/2 + x^3/3 - ... , Horner form:
// t = x * (1 + x*(-1/2 + x*(1/3 + ...)))
template <typename T, int32_t NTerms>
__aicore__ inline void Log1pTaylor(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count)
{
    static_assert(NTerms >= 1 && NTerms <= 9, "Log1pTaylor supports 1..9 terms");
    constexpr float c[] = {0.0f,        1.0f,         -1.0f / 2.0f, 1.0f / 3.0f,  -1.0f / 4.0f,
                           1.0f / 5.0f, -1.0f / 6.0f, 1.0f / 7.0f,  -1.0f / 8.0f, 1.0f / 9.0f};
    int32_t n = static_cast<int32_t>(count);
    Duplicate(dst, static_cast<T>(c[NTerms]), n);
    PipeBarrier<PIPE_V>();
    for (int32_t k = NTerms - 1; k >= 2; --k) {
        Mul(dst, dst, src, n);
        PipeBarrier<PIPE_V>();
        Adds(dst, dst, static_cast<T>(c[k]), n);
        PipeBarrier<PIPE_V>();
    }
    Mul(dst, dst, src, n);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, static_cast<T>(1.0f), n);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, src, n);
    PipeBarrier<PIPE_V>();
}

// Small |x|: Taylor polynomial (avoids fl(1+x) losing the tiny mantissa).
// Large |x|: log(1+x) via the Ln intrinsic computed in place on the input buffer.
template <typename T>
__aicore__ inline void Log1pBlend(const LocalTensor<T>& dst, const LocalTensor<T>& data,
                                  const LocalTensor<uint8_t>& mask, uint32_t count)
{
    using Traits = Log1pPolyTraits<T>;
    Abs(dst, data, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Compares(mask, dst, static_cast<T>(Traits::kThr), CMPMODE::LT, count);
    PipeBarrier<PIPE_V>();
    Log1pTaylor<T, Traits::kTerms>(dst, data, count);
    Adds(data, data, static_cast<T>(1.0f), static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Ln(data, data, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    Select(dst, mask, dst, data, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    PipeBarrier<PIPE_V>();
}

// Log rejects aliased dst/src tensors (TensorReuseLoopCheck): write results into the out queue buffer.
// Adds/Ln run in place on the input buffer, but only after the Taylor polynomial has already consumed x.
template <typename T>
class ForeachLog1pOutOfPlace : public KernelForeachUnary<T, ForeachLog1pOutOfPlace<T>, 1, INPUT_PARAMETER_COUNT, true> {
public:
    using Base = KernelForeachUnary<T, ForeachLog1pOutOfPlace<T>, 1, INPUT_PARAMETER_COUNT, true>;

    __aicore__ inline ForeachLog1pOutOfPlace() : Base(*this){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const ForeachCommonTilingData* tilingData)
    {
        Base::Init(x, y, workspace, tilingData);
        Base::pipe.InitBuffer(maskBuf, LOG1P_MASK_BUF_BYTES);
    }
    using Base::Process;

private:
    __aicore__ inline void Compute(uint32_t index, int64_t dataCount, LocalTensor<float>& float32Tensor,
                                   bool isRemainder)
    {
        (void)index;
        (void)float32Tensor;
        (void)isRemainder;
        LocalTensor<T> dataLocal = Base::dataQueue.template DeQue<T>();
        LocalTensor<T> outLocal = Base::outQueue.template AllocTensor<T>();
        LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
        uint32_t count = static_cast<uint32_t>(dataCount);
        constexpr uint32_t kAlign = (sizeof(T) == 2) ? 128U : 64U;
        uint32_t capacity = Base::maxDataCount < LOG1P_MAX_CHUNK ? static_cast<uint32_t>(Base::maxDataCount) :
                                                                   LOG1P_MAX_CHUNK;
        uint32_t chunk = AlignDown(capacity, kAlign);
        if (chunk == 0U) {
            chunk = kAlign;
        }
        for (uint32_t off = 0; off < count; off += chunk) {
            uint32_t cur = (count - off) > chunk ? chunk : (count - off);
            uint32_t work = AlignUp(cur, kAlign);
            Log1pBlend<T>(outLocal[off], dataLocal[off], mask, work);
        }
        Base::dataQueue.FreeTensor(dataLocal);
        Base::outQueue.template EnQue<T>(outLocal);
    }

    __aicore__ inline bool CopyOut(uint32_t index, int64_t dataCount, bool isRemainder) { return false; }

    __aicore__ inline void BeforeProcess() {}

    __aicore__ inline void AfterProcess() {}

    __aicore__ inline void CopyInPlus(uint32_t index, int64_t dataCount, bool isRemainder) {}

    __aicore__ inline void ProcessPlusInLoop(uint32_t index, uint64_t cursorStart) {}

    TBuf<TPosition::VECCALC> maskBuf;
    friend Base;
};

// bfloat16 path: compute in float32 scratch split into three regions (x/d, Taylor/final, step) and
// blend Taylor for small |x| with log(1+x) for large |x|.
class ForeachLog1pBf16OutOfPlace : public KernelForeachUnary<bfloat16_t, ForeachLog1pBf16OutOfPlace, 1, 2, true> {
public:
    using Base = KernelForeachUnary<bfloat16_t, ForeachLog1pBf16OutOfPlace, 1, 2, true>;

    __aicore__ inline ForeachLog1pBf16OutOfPlace() : Base(*this){};
    using Base::Init;
    using Base::Process;

private:
    __aicore__ inline void Compute(uint32_t index, int64_t dataCount, LocalTensor<float>& float32Tensor,
                                   bool isRemainder)
    {
        (void)index;
        (void)isRemainder;
        LocalTensor<bfloat16_t> dataLocal = Base::dataQueue.template DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> outLocal = Base::outQueue.template AllocTensor<bfloat16_t>();
        uint32_t count = static_cast<uint32_t>(dataCount);
        // Split the float scratch buffer into three regions: x/d, taylor/final, step.
        uint32_t chunk = AlignDown(static_cast<uint32_t>(Base::maxCastDataCount) * 2U / 3U, 64U);
        if (chunk == 0U) {
            chunk = 64U;
        }
        constexpr int32_t kTerms = 6;
        constexpr float kThr = 0.5f;
        for (uint32_t processed = 0; processed < count; processed += chunk) {
            uint32_t cur = (count - processed) > chunk ? chunk : (count - processed);
            uint32_t work = AlignUp(cur, 64U);
            LocalTensor<float> xBuf = float32Tensor;
            LocalTensor<float> tBuf = float32Tensor[chunk];
            LocalTensor<float> stepBuf = float32Tensor[2U * chunk];
            PipeBarrier<PIPE_V>();
            Cast(xBuf, dataLocal[processed], RoundMode::CAST_NONE, work);
            PipeBarrier<PIPE_V>();
            // step = clamp(1 - |x| / thr, 0, 1): 1 where Taylor is used, 0 where log(1+x) is used.
            Abs(stepBuf, xBuf, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Muls(stepBuf, stepBuf, -1.0f / kThr, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Adds(stepBuf, stepBuf, 1.0f, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Maxs(stepBuf, stepBuf, 0.0f, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Mins(stepBuf, stepBuf, 1.0f, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Log1pTaylor<float, kTerms>(tBuf, xBuf, work);
            Adds(xBuf, xBuf, 1.0f, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Ln(xBuf, xBuf, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Sub(tBuf, tBuf, xBuf, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Mul(tBuf, tBuf, stepBuf, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Add(tBuf, tBuf, xBuf, static_cast<int32_t>(work));
            PipeBarrier<PIPE_V>();
            Cast(outLocal[processed], tBuf, RoundMode::CAST_RINT, work);
            PipeBarrier<PIPE_V>();
        }
        Base::dataQueue.FreeTensor(dataLocal);
        Base::outQueue.template EnQue<bfloat16_t>(outLocal);
    }

    __aicore__ inline bool CopyOut(uint32_t index, int64_t dataCount, bool isRemainder) { return false; }

    __aicore__ inline void BeforeProcess() {}

    __aicore__ inline void AfterProcess() {}

    __aicore__ inline void CopyInPlus(uint32_t index, int64_t dataCount, bool isRemainder) {}

    __aicore__ inline void ProcessPlusInLoop(uint32_t index, uint64_t cursorStart) {}

    friend Base;
};

} // namespace

extern "C" __global__ __aicore__ void foreach_log1p(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    // foreach(vector) not need workspace
    GM_ADDR userWS = nullptr;

    if (TILING_KEY_IS(1)) {
        ForeachLog1pOutOfPlace<half> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        ForeachLog1pOutOfPlace<float> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    } else if (TILING_KEY_IS(4)) {
        ForeachLog1pBf16OutOfPlace op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
#endif
    }
}
