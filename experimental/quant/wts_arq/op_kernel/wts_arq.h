/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef __WTS_ARQ_H__
#define __WTS_ARQ_H__

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "wts_arq_tiling_data.h"
#include "wts_arq_tiling_key.h"

namespace NsWtsARQ {

using namespace AscendC;

template <typename T>
class KernelWtsARQ {
public:
    __aicore__ inline KernelWtsARQ() {}
    __aicore__ inline void Init(GM_ADDR w, GM_ADDR wMin, GM_ADDR wMax, GM_ADDR y,
        const WtsARQTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);
    __aicore__ inline void CopyOut(uint32_t progress, uint32_t count);
    __aicore__ inline void CastInToFloat(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t count);
    __aicore__ inline void CastFloatToOut(LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t count);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQueueW_;
    TQue<QuePosition::VECIN, 1> inQueueWMin_;
    TQue<QuePosition::VECIN, 1> inQueueWMax_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;

    TBuf<QuePosition::VECCALC> wFloatBuf_;
    TBuf<QuePosition::VECCALC> wMinFloatBuf_;
    TBuf<QuePosition::VECCALC> wMaxFloatBuf_;
    TBuf<QuePosition::VECCALC> yFloatBuf_;
    TBuf<QuePosition::VECCALC> scaleBuf_;
    TBuf<QuePosition::VECCALC> offsetBuf_;
    TBuf<QuePosition::VECCALC> qLowBuf_;
    TBuf<QuePosition::VECCALC> qHighBuf_;
    TBuf<QuePosition::VECCALC> oneBuf_;
    TBuf<QuePosition::VECCALC> invScaleBuf_;

    GlobalTensor<T> wGm_;
    GlobalTensor<T> wMinGm_;
    GlobalTensor<T> wMaxGm_;
    GlobalTensor<T> yGm_;

    uint32_t myElems_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t innerLoops_ = 0;
    uint32_t offsetFlag_ = 0;
    float qmaxLow_ = 128.0f;
    float qmaxHigh_ = 127.0f;
    float qmaxFull_ = 255.0f;
    float eps_ = 1.1920929e-07f;
};

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::Init(GM_ADDR w, GM_ADDR wMin, GM_ADDR wMax, GM_ADDR y,
    const WtsARQTilingData* tilingData)
{
    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t startOffset = blockIdx * tilingData->baseElems +
        (blockIdx < tilingData->pivot ? blockIdx : tilingData->pivot);
    myElems_ = tilingData->baseElems + (blockIdx < tilingData->pivot ? 1U : 0U);
    tileLength_ = tilingData->tileLength;
    innerLoops_ = tilingData->innerLoops;
    offsetFlag_ = tilingData->offsetFlag;
    qmaxLow_ = tilingData->qmaxLow;
    qmaxHigh_ = tilingData->qmaxHigh;
    qmaxFull_ = tilingData->qmaxFull;
    eps_ = tilingData->eps;

    wGm_.SetGlobalBuffer((__gm__ T*)w + startOffset, myElems_);
    wMinGm_.SetGlobalBuffer((__gm__ T*)wMin + startOffset, myElems_);
    wMaxGm_.SetGlobalBuffer((__gm__ T*)wMax + startOffset, myElems_);
    yGm_.SetGlobalBuffer((__gm__ T*)y + startOffset, myElems_);

    uint32_t qBytesIO = ((tileLength_ * sizeof(T) + 31U) / 32U) * 32U;
    uint32_t qBytesF32 = ((tileLength_ * sizeof(float) + 31U) / 32U) * 32U;
    uint32_t castAligned = ((tileLength_ + 15U) / 16U) * 16U * sizeof(float);
    if (castAligned > qBytesF32) {
        qBytesF32 = castAligned;
    }

    pipe_.InitBuffer(inQueueW_, 1, qBytesIO);
    pipe_.InitBuffer(inQueueWMin_, 1, qBytesIO);
    pipe_.InitBuffer(inQueueWMax_, 1, qBytesIO);
    pipe_.InitBuffer(outQueueY_, 1, qBytesIO);
    pipe_.InitBuffer(wFloatBuf_, qBytesF32);
    pipe_.InitBuffer(wMinFloatBuf_, qBytesF32);
    pipe_.InitBuffer(wMaxFloatBuf_, qBytesF32);
    pipe_.InitBuffer(yFloatBuf_, qBytesF32);
    pipe_.InitBuffer(scaleBuf_, qBytesF32);
    pipe_.InitBuffer(offsetBuf_, qBytesF32);
    pipe_.InitBuffer(qLowBuf_, qBytesF32);
    pipe_.InitBuffer(qHighBuf_, qBytesF32);
    pipe_.InitBuffer(oneBuf_, qBytesF32);
    pipe_.InitBuffer(invScaleBuf_, qBytesF32);

    LocalTensor<float> qLow = qLowBuf_.Get<float>();
    LocalTensor<float> qHigh = qHighBuf_.Get<float>();
    LocalTensor<float> one = oneBuf_.Get<float>();
    Duplicate(qLow, qmaxLow_, tileLength_);
    Duplicate(qHigh, qmaxHigh_, tileLength_);
    Duplicate(one, 1.0f, tileLength_);
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::Process()
{
    for (uint32_t i = 0; i < innerLoops_; ++i) {
        const uint32_t offset = i * tileLength_;
        if (offset >= myElems_) {
            break;
        }
        const uint32_t count = (offset + tileLength_ <= myElems_) ? tileLength_ : (myElems_ - offset);
        CopyIn(i, count);
        Compute(count);
        CopyOut(i, count);
    }
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::CopyIn(uint32_t progress, uint32_t count)
{
    LocalTensor<T> wLocal = inQueueW_.template AllocTensor<T>();
    LocalTensor<T> wMinLocal = inQueueWMin_.template AllocTensor<T>();
    LocalTensor<T> wMaxLocal = inQueueWMax_.template AllocTensor<T>();

    const uint32_t blockLen = count * sizeof(T);
    const uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
    const uint8_t rightPad = static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));

    DataCopyPad(wLocal, wGm_[progress * tileLength_], {1, static_cast<uint16_t>(blockLen), 0, 0},
        {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});
    DataCopyPad(wMinLocal, wMinGm_[progress * tileLength_], {1, static_cast<uint16_t>(blockLen), 0, 0},
        {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});
    DataCopyPad(wMaxLocal, wMaxGm_[progress * tileLength_], {1, static_cast<uint16_t>(blockLen), 0, 0},
        {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});

    inQueueW_.EnQue(wLocal);
    inQueueWMin_.EnQue(wMinLocal);
    inQueueWMax_.EnQue(wMaxLocal);
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::Compute(uint32_t count)
{
    LocalTensor<T> wLocal = inQueueW_.template DeQue<T>();
    LocalTensor<T> wMinLocal = inQueueWMin_.template DeQue<T>();
    LocalTensor<T> wMaxLocal = inQueueWMax_.template DeQue<T>();
    LocalTensor<T> yLocal = outQueueY_.template AllocTensor<T>();

    LocalTensor<float> wF = wFloatBuf_.Get<float>();
    LocalTensor<float> wMinF = wMinFloatBuf_.Get<float>();
    LocalTensor<float> wMaxF = wMaxFloatBuf_.Get<float>();
    LocalTensor<float> yF = yFloatBuf_.Get<float>();
    LocalTensor<float> scale = scaleBuf_.Get<float>();
    LocalTensor<float> offset = offsetBuf_.Get<float>();
    LocalTensor<float> qLow = qLowBuf_.Get<float>();
    LocalTensor<float> qHigh = qHighBuf_.Get<float>();
    LocalTensor<float> one = oneBuf_.Get<float>();
    LocalTensor<float> invScale = invScaleBuf_.Get<float>();

    CastInToFloat(wF, wLocal, count);
    CastInToFloat(wMinF, wMinLocal, count);
    CastInToFloat(wMaxF, wMaxLocal, count);

    Mins(wMinF, wMinF, 0.0f, count);
    Maxs(wMaxF, wMaxF, 0.0f, count);

    if (offsetFlag_ != 0U) {
        const float invFull = 1.0f / qmaxFull_;
        Muls(scale, wMaxF, invFull, count);
        Muls(offset, wMinF, invFull, count);
        Sub(scale, scale, offset, count);
        Maxs(scale, scale, eps_, count);
        Div(invScale, one, scale, count);

        Mul(offset, wMinF, invScale, count);
        LocalTensor<int32_t> intView = wMinF.template ReinterpretCast<int32_t>();
        Cast(intView, offset, RoundMode::CAST_RINT, count);
        Cast(offset, intView, RoundMode::CAST_NONE, count);
        Muls(offset, offset, -1.0f, count);
        Adds(offset, offset, -qmaxLow_, count);
    } else {
        Abs(scale, wMinF, count);
        Div(scale, scale, qLow, count);
        Div(offset, wMaxF, qHigh, count);
        Max(scale, scale, offset, count);
        Maxs(scale, scale, eps_, count);
        Div(invScale, one, scale, count);
    }

    Mul(yF, wF, invScale, count);
    LocalTensor<int32_t> intView2 = wF.template ReinterpretCast<int32_t>();
    Cast(intView2, yF, RoundMode::CAST_RINT, count);
    Cast(yF, intView2, RoundMode::CAST_NONE, count);

    if (offsetFlag_ != 0U) {
        Add(yF, yF, offset, count);
    }
    Mins(yF, yF, qmaxHigh_, count);
    Maxs(yF, yF, -qmaxLow_, count);
    if (offsetFlag_ != 0U) {
        Sub(yF, yF, offset, count);
    }
    Mul(yF, yF, scale, count);

    CastFloatToOut(yLocal, yF, count);
    outQueueY_.EnQue(yLocal);
    inQueueW_.FreeTensor(wLocal);
    inQueueWMin_.FreeTensor(wMinLocal);
    inQueueWMax_.FreeTensor(wMaxLocal);
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::CopyOut(uint32_t progress, uint32_t count)
{
    LocalTensor<T> yLocal = outQueueY_.template DeQue<T>();
    DataCopyPad(yGm_[progress * tileLength_], yLocal, {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0});
    outQueueY_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::CastInToFloat(LocalTensor<float>& dst, LocalTensor<T>& src,
    uint32_t count)
{
    if constexpr (std::is_same<T, float>::value) {
        Adds(dst, src, 0.0f, count);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, count);
    }
}

template <typename T>
__aicore__ inline void KernelWtsARQ<T>::CastFloatToOut(LocalTensor<T>& dst, LocalTensor<float>& src,
    uint32_t count)
{
    if constexpr (std::is_same<T, float>::value) {
        Adds(dst, src, 0.0f, count);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, count);
    }
}

} // namespace NsWtsARQ
#endif // __WTS_ARQ_H__
