/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file quant_max_v2_static_tensor_regbase.h
 * @brief QuantMaxV2 static per-tensor kernel base (scene 2)
 *
 * Static mode without groupList: y = Cast(x * scale[0]), amax[0] = max|x|.
 * Selected by TilingKey hasGroup=TENSOR. All group machinery is compiled out:
 * no groupList buffer, no binary search, no group loop — each core walks one
 * straight segment with the same deep-prefetch pipeline as the group base.
 * The merge stage is fixed to the G==1 single-group reduction.
 */

#ifndef QUANT_MAX_V2_STATIC_TENSOR_REGBASE_H
#define QUANT_MAX_V2_STATIC_TENSOR_REGBASE_H
#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

#include "kernel_operator.h"
#include "quant_max_v2_tiling_data.h"
#include "quant_max_v2_common.h"
#include "vf/quant_max_v2_vf.h"
#include "../inc/platform.h"

namespace NsQuantMaxV2 {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class QuantMaxV2StaticTensorRegbase : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2StaticTensorRegbase(const QuantMaxV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    // Static mode always computes amax alongside quantization.
    __aicore__ inline void Process();
    __aicore__ inline void PrefetchAmax();
    __aicore__ inline void DrainTailY();
    __aicore__ inline void MergeAmax();

private:
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // Same deep MTE2 prefetch pipeline as the group base (X_BUFFER_NUM - 1
    // in flight, 1-tile delayed write) — depth 4 confirmed optimal by the
    // D=2..6 sweep (perf_depth_sweep_20261103).
    constexpr static int32_t X_BUFFER_NUM = 4;
    constexpr static int32_t Y_BUFFER_NUM = 2;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8

    TPipe pipe_;
    TQue<QuePosition::VECIN, X_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, Y_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    LocalTensor<float> scaleLocal_;
    LocalTensor<float> maxLocal_;

    const QuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    float scaleValue_ = 0.0f;
    int64_t groupStride_ = 0; // fixed: align8(1) = 8
    uint16_t vectorLength_ = 0;
    // S-3: full-tile copies reuse prebuilt descriptor params.
    DataCopyExtParams fullInParams_;
    DataCopyExtParams fullOutParams_;
    int64_t totalCoreNum_;
    int64_t ubFactor_;
    int64_t actualCoreNum_;
    int64_t blockTailCoreNum_;
    int64_t blockFactor_;
    int64_t blockTailFactor_;
    int64_t tailYLen_ = 0;
    int64_t tailYOffset_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList,
                                                                            GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                                                            GM_ADDR workspace)
{
    (void)groupList;
    (void)yScale;
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    groupStride_ = FLOAT_ALIGN_ELEM; // single group, padded to align8
    totalCoreNum_ = tilingData_->totalCoreNum;
    ubFactor_ = tilingData_->ubFactor;
    fullInParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(T)), 0, 0, 0};
    fullOutParams_ = DataCopyExtParams{1, static_cast<uint32_t>(ubFactor_ * sizeof(U)), 0, 0, 0};
    actualCoreNum_ = tilingData_->actualCoreNum;
    blockTailCoreNum_ = tilingData_->blockTailCoreNum;
    blockFactor_ = tilingData_->blockFactor;
    blockTailFactor_ = tilingData_->blockTailFactor;
    vectorLength_ = VF_BYTES / sizeof(float);

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax is a mandatory output: the merge workspace is always required.
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);

    pipe_.InitBuffer(inQueueX_, X_BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, Y_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, sizeof(float));
    pipe_.InitBuffer(maxBuf_, groupStride_ * sizeof(float));
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE, groupStride_ * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    maxLocal_ = maxBuf_.Get<float>();

    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal_, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);

    // scale is consumed by scalar GetValue in Process; MTE2 alone does not
    // order the copy against the scalar pipe (RED-7).
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    scaleLocal_ = scaleBuf_.Get<float>();
    // Scene 2: one scale for the whole tensor — read once, no per-group load.
    scaleValue_ = scaleLocal_.GetValue(0);

    int64_t coreStart = 0;
    int64_t blockLen = 0;
    if (coreIdx_ < actualCoreNum_ - blockTailCoreNum_) {
        blockLen = blockFactor_;
        coreStart = coreIdx_ * blockLen;
    } else {
        blockLen = blockTailFactor_;
        coreStart = (actualCoreNum_ - blockTailCoreNum_) * blockFactor_ +
                    (coreIdx_ - (actualCoreNum_ - blockTailCoreNum_)) * blockLen;
    }

    const int64_t segLen = blockLen;
    const int64_t ubFactor = ubFactor_;
    const int64_t loopNum = segLen / ubFactor;
    const int64_t loopTail = segLen % ubFactor;

    // Deep prefetch: seed PREFETCH_DEPTH tiles ahead, then issue one more per
    // iteration (identical pipeline to the group base, single segment).
    constexpr int64_t PREFETCH_DEPTH = X_BUFFER_NUM - 1;
    constexpr int64_t OUTPUT_DELAY = Y_BUFFER_NUM - 1;
    const int64_t tileCount = loopNum + (loopTail != 0);
    for (int64_t s = 0; s < tileCount && s < PREFETCH_DEPTH; ++s) {
        const int64_t seedLen = (s == loopNum && loopTail != 0) ? loopTail : ubFactor;
        CopyInX(seedLen, coreStart + s * ubFactor);
    }
    for (int64_t i = 0; i < tileCount; ++i) {
        if (i + PREFETCH_DEPTH < tileCount) {
            const int64_t next = i + PREFETCH_DEPTH;
            const int64_t nextLen = (next == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyInX(nextLen, coreStart + next * ubFactor);
        }
        const int64_t curLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
        Compute(curLen);
        if (i >= OUTPUT_DELAY) {
            const int64_t prev = i - OUTPUT_DELAY;
            const int64_t prevLen = (prev == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyOutY(prevLen, coreStart + prev * ubFactor);
        }
    }
    // Keep the last Y queued until the partial maxima are globally visible.
    static_assert(Y_BUFFER_NUM == 2);
    if (tileCount != 0) {
        const int64_t last = tileCount - 1;
        tailYLen_ = (last == loopNum && loopTail != 0) ? loopTail : ubFactor;
        tailYOffset_ = coreStart + last * ubFactor;
    }

    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Complete partial-max stores before SyncAll; the queued final Y is drained afterward.
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    constexpr int64_t alignElements = ALIGN_BYTES / sizeof(T);
    // Fast path kept for performance (measured): segment starts are core
    // boundaries, aligned whenever the tiling block factor is — checked here
    // because blockFactor is not forced to a 32B multiple for every dtype.
    if (xLen % alignElements == 0 && xInOffset % alignElements == 0) {
        DataCopy<T>(xLocal, xGm_[xInOffset], xLen);
    } else if (xLen == ubFactor_) {
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad<T>(xLocal, xGm_[xInOffset], fullInParams_, padParams);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    }
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::Compute(int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.template AllocTensor<U>();

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, true, true>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), (__ubuf__ U*)outLocal.GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        scaleValue_, static_cast<uint32_t>(dataCount), 0, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.template DeQue<U>();
    if (yLen == ubFactor_) {
        DataCopyPad(yGm_[yOutOffset], outLocal, fullOutParams_);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
        DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    }
    outQueueY_.FreeTensor(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::PrefetchAmax()
{
    if (coreIdx_ != 0) {
        return;
    }
    // Called after SyncAll: every producer has completed its partial-max store.
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::DrainTailY()
{
    if (tailYLen_ != 0) {
        CopyOutY(tailYLen_, tailYOffset_);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticTensorRegbase<T, U, RoundMode>::MergeAmax()
{
    // Scene 2 fixed path: G==1 single-group reduction over the core maxima.
    if (coreIdx_ >= 1) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    // The padded lanes of every core's single-group maximum are zero; reduce
    // the contiguous core-by-group buffer in one VF.
    asc_vf_call<GroupedQuantMergeSingleGroupVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                                (__ubuf__ float*)merged.GetPhyAddr(),
                                                static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
    int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    inQueueGroupMax_.FreeTensor(groupMax);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        // max(abs(BF16)) is exactly representable in BF16; no arithmetic rounding.
        const uint32_t maxBits = merged.template ReinterpretCast<uint32_t>().GetValue(0);
        amaxLocal.template ReinterpretCast<uint16_t>().SetValue(0, static_cast<uint16_t>(maxBits >> 16));
        int32_t scalarToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3);
        SetFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
        WaitFlag<AscendC::HardEvent::S_MTE3>(scalarToMte3);
    } else {
        int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
        SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
        WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
        asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                             (__ubuf__ T*)amaxLocal.GetPhyAddr(), 1, vectorLength_);
    }
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_STATIC_TENSOR_REGBASE_H
