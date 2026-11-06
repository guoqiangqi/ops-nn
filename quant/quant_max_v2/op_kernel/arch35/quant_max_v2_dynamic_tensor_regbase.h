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
 * @file quant_max_v2_dynamic_tensor_regbase.h
 * @brief QuantMaxV2 dynamic per-tensor kernel base (scene 1)
 *
 * Dynamic mode without groupList: no xScale, scale = dstTypeMax / max|x| over
 * the whole tensor. Selected by TilingKey hasGroup=TENSOR. All group machinery
 * is compiled out: each core walks one straight segment twice (pass 1 forward
 * abs-max with the BF16 bit-level fast path, pass 2 reverse quantize-write
 * reusing the L2-hot tail), then the fixed G==1 single-group reduction derives
 * scale/amax/y_scale.
 */

#ifndef QUANT_MAX_V2_DYNAMIC_TENSOR_REGBASE_H
#define QUANT_MAX_V2_DYNAMIC_TENSOR_REGBASE_H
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
class QuantMaxV2DynamicTensorRegbase : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2DynamicTensorRegbase(const QuantMaxV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    template <bool Reverse>
    __aicore__ inline void Process();
    __aicore__ inline void MergeScale();
    __aicore__ inline void MergeAmax();
    __aicore__ inline void EmitYScale();

private:
    template <bool WriteY, bool ComputeMax>
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void ComputeDynamicBf16Max(int64_t dataCount);
    __aicore__ inline void FinalizeDynamicBf16GroupMax();
    __aicore__ inline LocalTensor<T> AcquireInputX();
    __aicore__ inline void ReleaseInputX();
    __aicore__ inline void FinalizeInputRing();
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // Same 4/3 deep-prefetch buffers as the group base; depth 4 confirmed
    // optimal by the D=2..6 sweep (perf_depth_sweep_20261103).
    constexpr static int32_t BUFFER_NUM = 4;
    constexpr static int32_t OUTPUT_BUFFER_NUM = 3;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8

    TPipe pipe_;
    // Fixed four-slot input ring; output and merge queues stay unchanged.
    TBuf<TPosition::VECCALC> inputBuf_;
    event_t inputReadyEvent_[BUFFER_NUM];
    event_t inputFreeEvent_[BUFFER_NUM];
    int64_t inputSlotStride_ = 0;
    uint32_t inputReadSlot_ = 0;
    uint32_t inputWriteSlot_ = 0;
    bool inputEventsAllocated_ = false;
    TQue<QuePosition::VECOUT, OUTPUT_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> yScaleBuf_;
    TBuf<TPosition::VECCALC> bf16TileMaxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> yScaleGm_;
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
    int64_t coreStart_ = 0;
    int64_t loopNum_ = 0;
    int64_t loopTail_ = 0;
    int64_t tileCount_ = 0;
    int64_t tileMaxCount_ = 0;
    // N-2T: number of pass2 reverse seeds already issued inside MergeScale.
    int64_t kIssued_ = 0;
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::Init(GM_ADDR x, GM_ADDR scale,
                                                                             GM_ADDR groupList, GM_ADDR y, GM_ADDR amax,
                                                                             GM_ADDR yScale, GM_ADDR workspace)
{
    (void)scale;
    (void)groupList;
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
    if (coreIdx_ < actualCoreNum_) {
        const int64_t normalCoreNum = actualCoreNum_ - blockTailCoreNum_;
        if (coreIdx_ < normalCoreNum) {
            coreStart_ = coreIdx_ * blockFactor_;
            loopNum_ = tilingData_->tensorBlockLoopNum;
            loopTail_ = tilingData_->tensorBlockLoopTail;
            tileCount_ = tilingData_->tensorBlockTileCount;
        } else {
            coreStart_ = tilingData_->tensorTailCoreStart + (coreIdx_ - normalCoreNum) * blockTailFactor_;
            loopNum_ = tilingData_->tensorTailLoopNum;
            loopTail_ = tilingData_->tensorTailLoopTail;
            tileCount_ = tilingData_->tensorTailTileCount;
        }
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax is a mandatory output.
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    yScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);

    const int64_t inputSlotBytes = ((ubFactor_ * sizeof(T) + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    inputSlotStride_ = inputSlotBytes / sizeof(T);
    pipe_.InitBuffer(inputBuf_, BUFFER_NUM * inputSlotBytes);
    pipe_.InitBuffer(outQueueY_, OUTPUT_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, sizeof(float));
    pipe_.InitBuffer(maxBuf_, groupStride_ * sizeof(float));
    pipe_.InitBuffer(yScaleBuf_, groupStride_ * sizeof(float));
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        pipe_.InitBuffer(bf16TileMaxBuf_, tilingData_->tensorBf16TileMaxBufferSize);
    }
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, groupStride_ * totalCoreNum_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE, groupStride_ * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    maxLocal_ = maxBuf_.Get<float>();

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);
    // Inactive cores still initialize max/amax state and participate in SyncAll,
    // but reserve no input-ring events. Cursors remain continuous across passes.
    if (coreIdx_ < actualCoreNum_) {
        for (int32_t slot = 0; slot < BUFFER_NUM; ++slot) {
            inputReadyEvent_[slot] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
            inputFreeEvent_[slot] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
            SetFlag<HardEvent::V_MTE2>(inputFreeEvent_[slot]);
        }
        inputEventsAllocated_ = true;
    }
}

template <typename T, typename U, uint64_t RoundMode>
template <bool Reverse>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    scaleLocal_ = scaleBuf_.Get<float>();

    // The host schedule is shared by pass1, merge prefetch and pass2.
    const int64_t segStart = coreStart_;
    const int64_t ubFactor = ubFactor_;
    const int64_t loopNum = loopNum_;
    const int64_t loopTail = loopTail_;
    const int64_t tileCount = tileCount_;

    if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
        tileMaxCount_ = 0;
    }

    if constexpr (Reverse) {
        // Scene 1: a single scale for the whole tensor — read once.
        scaleValue_ = scaleLocal_.GetValue(0);
        // Prefetch depth must track the input queue depth (P0-1): with fewer
        // buffers than prefetchDepth + 1 the extra AllocTensor deadlocks.
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
        constexpr int64_t outputDelay = OUTPUT_BUFFER_NUM - 1;
        if (tileCount != 0) {
            const int64_t lastTile = tileCount - 1;
            // N-2T: revSeed starts from kIssued_ — tiles already pre-seeded
            // inside MergeScale (under the merge window). kIssued_=0 means
            // MergeScale didn't run (early return) → full seed loop.
            for (int64_t revSeed = kIssued_; revSeed < tileCount && revSeed < prefetchDepth; ++revSeed) {
                const int64_t seed = lastTile - revSeed;
                const int64_t seedLen = (seed == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyInX(seedLen, segStart + seed * ubFactor);
            }
            for (int64_t revStep = 0; revStep < tileCount; ++revStep) {
                const int64_t i = lastTile - revStep;
                if (i >= prefetchDepth) {
                    CopyInX(ubFactor, segStart + (i - prefetchDepth) * ubFactor);
                }
                const int64_t tileLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                Compute<true, false>(tileLen);
                if (revStep >= outputDelay) {
                    const int64_t previous = i + outputDelay;
                    const int64_t previousLen = (previous == loopNum && loopTail != 0) ? loopTail : ubFactor;
                    CopyOutY(previousLen, segStart + previous * ubFactor);
                }
            }
            const int64_t remaining = (tileCount < outputDelay) ? tileCount : outputDelay;
            for (int64_t i = remaining - 1; i >= 0; --i) {
                const int64_t tileLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyOutY(tileLen, segStart + i * ubFactor);
            }
        }
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
        for (int64_t i = 0; i < tileCount && i < prefetchDepth; ++i) {
            const int64_t tileLen = (i == loopNum) ? loopTail : ubFactor;
            CopyInX(tileLen, segStart + i * ubFactor);
        }
        for (int64_t i = 0; i < tileCount; ++i) {
            if (i + prefetchDepth < tileCount) {
                const int64_t next = i + prefetchDepth;
                const int64_t nextLen = (next == loopNum) ? loopTail : ubFactor;
                CopyInX(nextLen, segStart + next * ubFactor);
            }
            ComputeDynamicBf16Max((i == loopNum) ? loopTail : ubFactor);
        }
    } else {
        // X-B: depth-3 forward prefetch — the same seed/refill structure as
        // the bf16 and reverse paths (buffers are already allocated 4-deep,
        // the old depth-1 lookahead paid for 4 slots and used 2).
        constexpr int64_t prefetchDepth = BUFFER_NUM - 1;
        for (int64_t i = 0; i < tileCount && i < prefetchDepth; ++i) {
            const int64_t tileLen = (i == loopNum) ? loopTail : ubFactor;
            CopyInX(tileLen, segStart + i * ubFactor);
        }
        for (int64_t i = 0; i < tileCount; ++i) {
            if (i + prefetchDepth < tileCount) {
                const int64_t next = i + prefetchDepth;
                const int64_t nextLen = (next == loopNum) ? loopTail : ubFactor;
                CopyInX(nextLen, segStart + next * ubFactor);
            }
            Compute<false, true>((i == loopNum) ? loopTail : ubFactor);
        }
    }

    if constexpr (!Reverse && IsSameType<T, bfloat16_t>::value) {
        FinalizeDynamicBf16GroupMax();
    }

    if constexpr (Reverse) {
        // All input tiles have been consumed and the original delayed Y
        // queue has been flushed. Consume free tokens before releasing IDs.
        FinalizeInputRing();
        return;
    }
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Drain the copy-out before SyncAll: MergeScale/MergeAmax overwrite
    // maxBuf_ right after the barrier (KERNEL-10 WAR hazard).
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <bool WriteY, bool ComputeMax>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::Compute(int64_t dataCount)
{
    if constexpr (IsSameType<T, bfloat16_t>::value && !WriteY && ComputeMax) {
        ComputeDynamicBf16Max(dataCount);
        return;
    }

    LocalTensor<T> xLocal = AcquireInputX();
    LocalTensor<U> outLocal;
    __ubuf__ U* outAddr = nullptr;
    if constexpr (WriteY) {
        outLocal = outQueueY_.template AllocTensor<U>();
        outAddr = (__ubuf__ U*)outLocal.GetPhyAddr();
    }

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, WriteY, ComputeMax>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), outAddr, (__ubuf__ float*)maxLocal_.GetPhyAddr(), scaleValue_,
        static_cast<uint32_t>(dataCount), 0, vectorLength_);

    ReleaseInputX();
    if constexpr (WriteY) {
        outQueueY_.EnQue(outLocal);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::FinalizeDynamicBf16GroupMax()
{
    uint32_t count = static_cast<uint32_t>(tileMaxCount_);
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    // No scalar V_S drain: cross-VF UB store->load ordering is guaranteed on
    // the vector pipe (same rationale as the group base).
    asc_vf_call<GroupedQuantBf16GroupMaxVf<T, U, RoundMode>>(
        (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        count, vlB16);
    tileMaxCount_ = 0;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::ComputeDynamicBf16Max(int64_t dataCount)
{
    LocalTensor<T> xLocal = AcquireInputX();
    const uint32_t vlB16 = VF_BYTES / sizeof(uint16_t);

    asc_vf_call<GroupedQuantBf16TileMaxVf>(
        (__ubuf__ uint16_t*)xLocal.GetPhyAddr(), (__ubuf__ uint16_t*)bf16TileMaxBuf_.Get<uint16_t>().GetPhyAddr(),
        static_cast<uint32_t>(dataCount), static_cast<uint32_t>(tileMaxCount_), vlB16);

    ++tileMaxCount_;
    ReleaseInputX();
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline LocalTensor<T> QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::AcquireInputX()
{
    WaitFlag<HardEvent::MTE2_V>(inputReadyEvent_[inputReadSlot_]);
    return inputBuf_.template Get<T>()[inputReadSlot_ * inputSlotStride_];
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::ReleaseInputX()
{
    // Issued after the VF: MTE2 cannot overwrite this slot until Vector's
    // final input read has completed. Y has its independent output queue.
    SetFlag<HardEvent::V_MTE2>(inputFreeEvent_[inputReadSlot_]);
    inputReadSlot_ = (inputReadSlot_ + 1) & (BUFFER_NUM - 1);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::FinalizeInputRing()
{
    if (!inputEventsAllocated_) {
        return;
    }
    // Even a never-used slot owns one initial free token. Every ready token
    // was consumed by AcquireInputX; no ready flag remains at this point.
    for (int32_t slot = 0; slot < BUFFER_NUM; ++slot) {
        WaitFlag<HardEvent::V_MTE2>(inputFreeEvent_[slot]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(inputFreeEvent_[slot]);
    }
    inputEventsAllocated_ = false;
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    const uint32_t slot = inputWriteSlot_;
    WaitFlag<HardEvent::V_MTE2>(inputFreeEvent_[slot]);
    LocalTensor<T> xLocal = inputBuf_.template Get<T>()[slot * inputSlotStride_];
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
    SetFlag<HardEvent::MTE2_V>(inputReadyEvent_[slot]);
    inputWriteSlot_ = (inputWriteSlot_ + 1) & (BUFFER_NUM - 1);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::MergeScale()
{
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // Scene 1 fixed path: single group — the whole core matrix is contiguous
    // and 32-byte aligned.
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    // N-2T: pre-issue pass2's first consumed tiles (the LAST tiles, where
    // the reverse walk starts) right here in MergeScale — after the matrix
    // copy lands, before the VF merge runs — so their DMA streams under the
    // merge window. Strictly post-barrier (SyncAll in the kernel shell has
    // already passed); in-flight at this point is 0 of BUFFER_NUM.
    // Tensor path is distinct from the N-2 group-path rejection: matrix is
    // only 2KB (vs 98KB), the merge window MTE2 is idle, no bandwidth
    // contention with pass2 prefetch exists.
    if (coreIdx_ < actualCoreNum_) {
        const int64_t coreStartN2 = coreStart_;
        const int64_t loopNumN2 = loopNum_;
        const int64_t loopTailN2 = loopTail_;
        const int64_t tileCountN2 = tileCount_;
        constexpr int64_t kPrefetchDepth = BUFFER_NUM - 1;
        kIssued_ = 0;
        for (int64_t s = 0; s < tileCountN2 && s < kPrefetchDepth; ++s) {
            const int64_t seedIdx = tileCountN2 - 1 - s;
            const int64_t seedLen = (seedIdx == loopNumN2 && loopTailN2 != 0) ? loopTailN2 : ubFactor_;
            CopyInX(seedLen, coreStartN2 + seedIdx * ubFactor_);
            ++kIssued_;
        }
    }

    LocalTensor<float> quantScale = scaleBuf_.Get<float>();
    LocalTensor<float> merged = maxBuf_.Get<float>();
    // The padded lanes of every core's single-group maximum are zero.
    // Reduce the contiguous core-by-group buffer instead of reading one
    // strided value per core with scalar GetValue.
    asc_vf_call<GroupedQuantMergeSingleGroupVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                                (__ubuf__ float*)merged.GetPhyAddr(),
                                                static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
    int32_t vectorToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    SetFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    WaitFlag<AscendC::HardEvent::V_S>(vectorToScalar);
    const float amax = merged.GetValue(0);
    quantScale.SetValue(0, amax > 0.0f ? tilingData_->dstTypeMax / amax : 0.0f);
    inQueueGroupMax_.FreeTensor(groupMax);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::MergeAmax()
{
    if (coreIdx_ >= 1) {
        return;
    }
    // MergeScale already left the single-group maximum in maxLocal_.
    LocalTensor<float> merged = maxBuf_.Get<float>();

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                         (__ubuf__ T*)amaxLocal.GetPhyAddr(), 1, vectorLength_);
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, copyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2DynamicTensorRegbase<T, U, RoundMode>::EmitYScale()
{
    // Let core 1 write y_scale while core 0 converts and writes amax.
    if (coreIdx_ != (actualCoreNum_ > 1 ? 1 : 0)) {
        return;
    }
    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> yScale = yScaleBuf_.Get<float>();
    // T-2: one named VF; amax is a max of absolute values, so clamping at
    // zero is the only special case; dstTypeMax <= 0 yields all zeros.
    if (tilingData_->dstTypeMax > 0.0f) {
        asc_vf_call<GroupedQuantEmitYScaleVf<T, U, RoundMode>>((__ubuf__ float*)merged.GetPhyAddr(),
                                                               (__ubuf__ float*)yScale.GetPhyAddr(), 1,
                                                               1.0f / tilingData_->dstTypeMax, vectorLength_);
    } else {
        Duplicate<float>(yScale, 0.0f, 1);
    }
    int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(yScaleGm_, yScale, copyParams);
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_DYNAMIC_TENSOR_REGBASE_H
