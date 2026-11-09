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
 * @file quant_max_v2_static_group_regbase.h
 * @brief QuantMaxV2 static per-group kernel base (scene 4)
 *
 * Static mode + groupList present: xScale is always present, y = Cast(x * scale[g]).
 * Selected by TilingKey hasGroup=GROUP; the group loop, T-4 boundary carry and
 * N-1 hierarchical merge live here. The per-tensor scene uses
 * quant_max_v2_static_tensor_regbase.h; dynamic scenes use the dynamic
 * bases. groupList is unconditionally loaded — no hasGroupList runtime branch.
 */

#ifndef QUANT_MAX_V2_STATIC_GROUP_REGBASE_H
#define QUANT_MAX_V2_STATIC_GROUP_REGBASE_H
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
class QuantMaxV2StaticGroupRegbase : public QuantMaxV2Base<T, U, RoundMode> {
public:
    __aicore__ inline explicit QuantMaxV2StaticGroupRegbase(const QuantMaxV2TilingData* tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                GM_ADDR workspace);
    // Static mode always computes amax alongside quantization.
    __aicore__ inline void Process();
    template <int64_t ChunkTiles>
    __aicore__ inline void ProcessCyclic();
    __aicore__ inline void MergeAmax();

private:
    // N-1: hierarchical merge slab head. Each of the first 8 cores reduces a
    // contiguous slab of the [core][group] matrix; results go to slabMaxGm_.
    __aicore__ inline void MergeAmaxSlab();

private:
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    // Static mode runs a deep MTE2 prefetch pipeline: more input buffers let
    // the next tiles' DMAs issue while earlier ones compute. Depth is
    // X_BUFFER_NUM - 1; the output side keeps a 1-tile delayed write.
    constexpr static bool USE_CYCLIC_SCHEDULE = false;
    constexpr static int32_t X_BUFFER_NUM = 4;
    constexpr static int32_t Y_BUFFER_NUM = 2;
    constexpr static int32_t NUM_ONE_QUEUE = 1;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t VF_BYTES = platform::GetVRegSize();
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float); // 8
    // N-1: hierarchical merge uses 8 slab heads; workspace gains a
    // [8][groupStride] slab-max area right after the [core][group] matrix.
    constexpr static int32_t MERGE_SLAB_COUNT = 8;
    constexpr static int64_t MERGE_SLAB_MIN_GROUPS = 64;

    TPipe pipe_;
    TQue<QuePosition::VECIN, X_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, Y_BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TQue<QuePosition::VECIN, NUM_ONE_QUEUE> inQueueGroupMax_;
    TQue<QuePosition::VECOUT, NUM_ONE_QUEUE> outQueueAmax_;

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> coreGroupMaxGm_;
    // N-1: slab-max area = [8][groupStride] floats after the core matrix.
    GlobalTensor<float> slabMaxGm_;
    LocalTensor<float> scaleLocal_;
    LocalTensor<int64_t> groupListLocal_;
    LocalTensor<float> maxLocal_;

    const QuantMaxV2TilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t groupStride_ = 0;
    int64_t dim1_ = 0;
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
};

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList,
                                                                           GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                                                           GM_ADDR workspace)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;
    groupStride_ = (numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM;
    dim1_ = tilingData_->dim1;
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
    // Scene 4: groupList is always present in this base.
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    // amax is a mandatory output: the merge workspace is always required.
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));
    coreGroupMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
                                    groupStride_ * totalCoreNum_);
    // N-1: slab-max area lives right after the core matrix in the workspace.
    slabMaxGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE + groupStride_ * totalCoreNum_ * sizeof(float)),
        MERGE_SLAB_COUNT * groupStride_);

    pipe_.InitBuffer(inQueueX_, X_BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, Y_BUFFER_NUM, ubFactor_ * sizeof(U));
    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    pipe_.InitBuffer(maxBuf_,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float));
    // S4-2: size the merge queue to the hierarchical reality — the slab heads
    // copy at most ceil(cores/8) rows and the final merge at most 8 — instead
    // of the pre-split full [cores][groupStride] matrix. The host mirror in
    // CalcUbFactor sizes the same way (predicate identical, using the total
    // core count conservatively).
    const bool mergeHierarchical = numGroups_ >= MERGE_SLAB_MIN_GROUPS && actualCoreNum_ > MERGE_SLAB_COUNT;
    const int64_t mergeRows = mergeHierarchical ? (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT :
                                                  actualCoreNum_;
    pipe_.InitBuffer(inQueueGroupMax_, NUM_ONE_QUEUE, mergeRows * groupStride_ * sizeof(float) + VF_BYTES);
    pipe_.InitBuffer(outQueueAmax_, NUM_ONE_QUEUE,
                     ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(T));

    scaleLocal_ = scaleBuf_.Get<float>();
    groupListLocal_ = groupListBuf_.Get<int64_t>();
    maxLocal_ = maxBuf_.Get<float>();

    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal_, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    DataCopyExtParams groupListCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal_, groupListGm_[0], groupListCopyParams, {false, 0, 0, 0});

    Duplicate<float>(maxLocal_, 0.0f, groupStride_);

    // scale/groupList are consumed by scalar GetValue in Process; MTE2_V
    // alone does not order the copies against the scalar pipe (RED-7).
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    int32_t eventIDMTE2ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<AscendC::HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::Process()
{
    // Select the original scheme for the independent reciprocal ablation.
    // The alternative block-cyclic scheme is retained for subsequent tuning.
    if constexpr (IsSameType<T, bfloat16_t>::value && USE_CYCLIC_SCHEDULE) {
        // Larger chunks amortize group changes; small-G keeps the old path
        // and its original BF16 tile-max scratch capacity.
        if (numGroups_ >= 16) {
            ProcessCyclic<16>();
            return;
        }
    }
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }

    groupListLocal_ = groupListBuf_.Get<int64_t>();
    scaleLocal_ = scaleBuf_.Get<float>();

    int64_t coreStart = 0;
    if (coreIdx_ < actualCoreNum_ - blockTailCoreNum_) {
        blockLen_ = blockFactor_;
        coreStart = coreIdx_ * blockLen_;
    } else {
        blockLen_ = blockTailFactor_;
        coreStart = (actualCoreNum_ - blockTailCoreNum_) * blockFactor_ +
                    (coreIdx_ - (actualCoreNum_ - blockTailCoreNum_)) * blockLen_;
    }

    int64_t coreEnd = coreStart + blockLen_;
    // groupList contains cumulative end rows, so both bounds are monotonic.
    int64_t firstGroup = 0;
    int64_t lastGroup = 0;
    if (numGroups_ > 1) {
        int64_t low = 0;
        int64_t high = numGroups_;
        while (low < high) {
            int64_t mid = low + (high - low) / 2;
            if (groupListLocal_.GetValue(mid) * dim1_ <= coreStart) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        firstGroup = (low == numGroups_) ? 0 : low;

        low = firstGroup;
        high = numGroups_;
        while (low < high) {
            int64_t mid = low + (high - low) / 2;
            if (groupListLocal_.GetValue(mid) * dim1_ < coreEnd) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        lastGroup = (low == numGroups_) ? -1 : low;
    }
    // T-4: group boundaries are cumulative, so the next group's start is this
    // group's end — carry it instead of a second scalar GetValue per group.
    int64_t groupStart = (firstGroup == 0) ? 0 : groupListLocal_.GetValue(firstGroup - 1) * dim1_;
    for (int64_t groupStep = firstGroup; groupStep <= lastGroup; ++groupStep) {
        int64_t g = groupStep;
        int64_t groupEnd = groupListLocal_.GetValue(g) * dim1_;
        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;
        groupStart = groupEnd;

        if (segLen <= 0) {
            continue;
        }

        scaleValue_ = scaleLocal_.GetValue(g);
        const int64_t ubFactor = ubFactor_;
        const int64_t loopNum = QuantMaxExactDivide(segLen, ubFactor, tilingData_->tileDivReciprocal);
        const int64_t loopTail = segLen - loopNum * ubFactor;

        // Deep prefetch: seed PREFETCH_DEPTH tiles ahead, then issue one more
        // per iteration so the MTE2 pipe stays full across the group segment.
        // (No lambdas in device code — tile lengths are explicit ternaries.)
        constexpr int64_t PREFETCH_DEPTH = X_BUFFER_NUM - 1;
        constexpr int64_t OUTPUT_DELAY = Y_BUFFER_NUM - 1;
        const int64_t tileCount = loopNum + (loopTail != 0);
        for (int64_t s = 0; s < tileCount && s < PREFETCH_DEPTH; ++s) {
            const int64_t seedLen = (s == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyInX(seedLen, segStart + s * ubFactor);
        }
        for (int64_t i = 0; i < tileCount; ++i) {
            if (i + PREFETCH_DEPTH < tileCount) {
                const int64_t next = i + PREFETCH_DEPTH;
                const int64_t nextLen = (next == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyInX(nextLen, segStart + next * ubFactor);
            }
            const int64_t curLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
            Compute(curLen, g);
            if (i >= OUTPUT_DELAY) {
                const int64_t prev = i - OUTPUT_DELAY;
                const int64_t prevLen = (prev == loopNum && loopTail != 0) ? loopTail : ubFactor;
                CopyOutY(prevLen, segStart + prev * ubFactor);
            }
        }
        const int64_t drainFrom = tileCount > OUTPUT_DELAY ? tileCount - OUTPUT_DELAY : 0;
        for (int64_t i = drainFrom; i < tileCount; ++i) {
            const int64_t drainLen = (i == loopNum && loopTail != 0) ? loopTail : ubFactor;
            CopyOutY(drainLen, segStart + i * ubFactor);
        }
    }

    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Drain the copy-out before SyncAll: MergeAmax overwrites maxBuf_ on the
    // vector (and G<8 scalar) pipe right after the barrier, and SyncAll does
    // not flush this core's MTE3 reads (KERNEL-10 WAR hazard).
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
template <int64_t ChunkTiles>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::ProcessCyclic()
{
    static_assert(ChunkTiles > 0, "A cyclic chunk must contain at least one tile");
    if (coreIdx_ >= actualCoreNum_) {
        return;
    }
    // Mirror the dual-axis operator: number blocks continuously across groups
    // and distribute them round-robin. Each core retains one partial max/group.
    // Unlike MX quantization, whole-group quantization still merges these maxima.
    int64_t globalChunkBase = 0;
    int64_t groupStart = 0;
    for (int64_t g = 0; g < numGroups_; ++g) {
        const int64_t groupEnd = groupListLocal_.GetValue(g) * dim1_;
        const int64_t groupLen = groupEnd - groupStart;
        const int64_t tiles = QuantMaxExactDivide(groupLen + ubFactor_ - 1, ubFactor_, tilingData_->tileDivReciprocal);
        const int64_t chunks = (tiles + ChunkTiles - 1) / ChunkTiles;
        const int64_t baseRemainder = globalChunkBase - QuantMaxExactDivide(globalChunkBase, actualCoreNum_,
                                                                            tilingData_->coreDivReciprocal) *
                                                            actualCoreNum_;
        const int64_t firstUnwrapped = coreIdx_ - baseRemainder + actualCoreNum_;
        const int64_t first = firstUnwrapped >= actualCoreNum_ ? firstUnwrapped - actualCoreNum_ : firstUnwrapped;
        globalChunkBase += chunks;
        if (first >= chunks) {
            groupStart = groupEnd;
            continue;
        }
        const int64_t ownedChunks = QuantMaxExactDivide(chunks - first + actualCoreNum_ - 1, actualCoreNum_,
                                                        tilingData_->coreDivReciprocal);
        const int64_t lastChunk = first + (ownedChunks - 1) * actualCoreNum_;
        const int64_t lastCount = (tiles - lastChunk * ChunkTiles < ChunkTiles) ? tiles - lastChunk * ChunkTiles :
                                                                                  ChunkTiles;
        const int64_t ownedTiles = (ownedChunks - 1) * ChunkTiles + lastCount;
        scaleValue_ = scaleLocal_.GetValue(g);
        constexpr int64_t prefetchDepth = X_BUFFER_NUM - 1;
        constexpr int64_t outputDelay = Y_BUFFER_NUM - 1;
        for (int64_t s = 0; s < ownedTiles && s < prefetchDepth; ++s) {
            const int64_t seedLogical = s;
            const int64_t seedTile = (first + (seedLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                     seedLogical % ChunkTiles;
            const int64_t seedOffset = groupStart + seedTile * ubFactor_;
            const int64_t seedLen = (groupEnd - seedOffset < ubFactor_) ? groupEnd - seedOffset : ubFactor_;
            CopyInX(seedLen, seedOffset);
        }
        for (int64_t i = 0; i < ownedTiles; ++i) {
            if (i + prefetchDepth < ownedTiles) {
                const int64_t nextLogical = i + prefetchDepth;
                const int64_t nextTile = (first + (nextLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                         nextLogical % ChunkTiles;
                const int64_t nextOffset = groupStart + nextTile * ubFactor_;
                const int64_t nextLen = (groupEnd - nextOffset < ubFactor_) ? groupEnd - nextOffset : ubFactor_;
                CopyInX(nextLen, nextOffset);
            }
            const int64_t curLogical = i;
            const int64_t curTile = (first + (curLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                    curLogical % ChunkTiles;
            const int64_t curOffset = groupStart + curTile * ubFactor_;
            const int64_t curLen = (groupEnd - curOffset < ubFactor_) ? groupEnd - curOffset : ubFactor_;
            Compute(curLen, g);
            if (i >= outputDelay) {
                const int64_t outLogical = i - outputDelay;
                const int64_t outTile = (first + (outLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                        outLogical % ChunkTiles;
                const int64_t outOffset = groupStart + outTile * ubFactor_;
                const int64_t outLen = (groupEnd - outOffset < ubFactor_) ? groupEnd - outOffset : ubFactor_;
                CopyOutY(outLen, outOffset);
            }
        }
        const int64_t drainFrom = ownedTiles > outputDelay ? ownedTiles - outputDelay : 0;
        for (int64_t i = drainFrom; i < ownedTiles; ++i) {
            const int64_t drainLogical = i;
            const int64_t drainTile = (first + (drainLogical / ChunkTiles) * actualCoreNum_) * ChunkTiles +
                                      drainLogical % ChunkTiles;
            const int64_t drainOffset = groupStart + drainTile * ubFactor_;
            const int64_t drainLen = (groupEnd - drainOffset < ubFactor_) ? groupEnd - drainOffset : ubFactor_;
            CopyOutY(drainLen, drainOffset);
        }
        groupStart = groupEnd;
    }
    LocalTensor<float> tileMaxLocal = maxBuf_.Get<float>();
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(coreGroupMaxGm_[coreIdx_ * groupStride_], tileMaxLocal, copyParams);

    // Drain the copy-out before SyncAll: MergeAmax overwrites maxBuf_ on the
    // vector (and G<8 scalar) pipe right after the barrier, and SyncAll does
    // not flush this core's MTE3 reads (KERNEL-10 WAR hazard).
    int32_t eventIDMTE3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
    int32_t eventIDMTE3ToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<AscendC::HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    // Group segments can start at unaligned offsets, so every copy goes through
    // the pad path (the !hasGroupList 32B-aligned DataCopy fast path lives in
    // the per-tensor base only).
    if (xLen == ubFactor_) {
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
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t groupIndex)
{
    LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.template AllocTensor<U>();

    asc_vf_call<GroupedQuantComputeVf<T, U, RoundMode, true, true>>(
        (__ubuf__ T*)xLocal.GetPhyAddr(), (__ubuf__ U*)outLocal.GetPhyAddr(), (__ubuf__ float*)maxLocal_.GetPhyAddr(),
        scaleValue_, static_cast<uint32_t>(dataCount), groupIndex, vectorLength_);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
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
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::MergeAmaxSlab()
{
    // N-1: each of the first MERGE_SLAB_COUNT cores reduces one contiguous
    // slab of the [core][group] matrix to per-group partial maxima in GM.
    if (coreIdx_ >= MERGE_SLAB_COUNT || coreIdx_ >= actualCoreNum_) {
        return;
    }
    const int64_t slabCores = (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT;
    const int64_t slabStart = coreIdx_ * slabCores;
    int64_t slabEnd = slabStart + slabCores;
    if (slabEnd > actualCoreNum_) {
        slabEnd = actualCoreNum_;
    }
    const int64_t slabLen = slabEnd - slabStart;
    if (slabLen <= 0) {
        return;
    }

    LocalTensor<float> slabLocal = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    DataCopy<float>(groupMax, coreGroupMaxGm_[slabStart * groupStride_], slabLen * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

    if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)slabLocal.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(slabLen), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float maximum = 0.0f;
            for (int64_t core = 0; core < slabLen; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                maximum = part > maximum ? part : maximum;
            }
            slabLocal.SetValue(g, maximum);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);

    int32_t vectorToMte3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3);
    DataCopyExtParams slabCopyParams{1, static_cast<uint32_t>(groupStride_ * sizeof(float)), 0, 0, 0};
    DataCopyPad<float>(slabMaxGm_[coreIdx_ * groupStride_], slabLocal, slabCopyParams);
    // Drain before the second SyncAll (KERNEL-10 WAR on slabMaxGm_).
    int32_t mte3ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V);
    SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToV);
    WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToV);
}

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void QuantMaxV2StaticGroupRegbase<T, U, RoundMode>::MergeAmax()
{
    // N-1: hierarchical 8-slab merge. Gated on numGroups >= 64 to avoid
    // overhead for small G (slab merge cost dominates the single-core tail).
    const bool useHierarchical = numGroups_ >= MERGE_SLAB_MIN_GROUPS && actualCoreNum_ > MERGE_SLAB_COUNT;

    if (useHierarchical) {
        if (coreIdx_ == 0) {
            MergeAmaxSlab(); // core 0 is also a slab head
        } else {
            MergeAmaxSlab();
        }
        // All cores reach the second barrier; non-slab cores just pass through.
        SyncAll();

        if (coreIdx_ >= 1) {
            return;
        }
        // Final: core0 reads [8][groupStride] slab maxima (contiguous) and
        // does a MERGE_SLAB_COUNT-way max per group.
        LocalTensor<float> merged = maxBuf_.Get<float>();
        LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
        int32_t slabCount = (actualCoreNum_ + MERGE_SLAB_COUNT - 1) / MERGE_SLAB_COUNT;
        // Effective slabs with data (some may be empty at the tail).
        int32_t effSlabs = static_cast<int32_t>((actualCoreNum_ + slabCount - 1) / slabCount);
        DataCopy<float>(groupMax, slabMaxGm_, effSlabs * groupStride_);
        inQueueGroupMax_.EnQue(groupMax);
        groupMax = inQueueGroupMax_.DeQue<float>();
        int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
        SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
        WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);

        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)merged.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(effSlabs), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        inQueueGroupMax_.FreeTensor(groupMax);

        int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
        SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
        WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

        LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
        asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>(
            (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ T*)amaxLocal.GetPhyAddr(), numGroups_, vectorLength_);
        outQueueAmax_.EnQue(amaxLocal);
        amaxLocal = outQueueAmax_.DeQue<T>();
        DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
        DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
        outQueueAmax_.FreeTensor(amaxLocal);
        return;
    }

    // Original single-core path (small G or few cores).
    if (coreIdx_ >= 1) {
        return;
    }
    LocalTensor<float> merged = maxBuf_.Get<float>();
    LocalTensor<float> groupMax = inQueueGroupMax_.AllocTensor<float>();
    // D-2: coreGroupMaxGm_ is a dense [core][group] matrix, so one contiguous
    // copy replaces actualCoreNum_ descriptors. groupStride_ is 8-float aligned.
    DataCopy<float>(groupMax, coreGroupMaxGm_, actualCoreNum_ * groupStride_);
    inQueueGroupMax_.EnQue(groupMax);
    groupMax = inQueueGroupMax_.DeQue<float>();
    int32_t copyToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    SetFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    WaitFlag<AscendC::HardEvent::MTE2_S>(copyToScalar);
    if (numGroups_ == 1) {
        asc_vf_call<GroupedQuantMergeSingleGroupVf>(
            (__ubuf__ float*)groupMax.GetPhyAddr(), (__ubuf__ float*)merged.GetPhyAddr(),
            static_cast<uint32_t>(actualCoreNum_ * groupStride_), vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else if (numGroups_ >= FLOAT_ALIGN_ELEM) {
        asc_vf_call<GroupedQuantMergeAmaxVf>((__ubuf__ float*)groupMax.GetPhyAddr(),
                                             (__ubuf__ float*)merged.GetPhyAddr(), numGroups_,
                                             static_cast<uint16_t>(actualCoreNum_), groupStride_, vectorLength_);
        int32_t reductionToScalar = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
        SetFlag<AscendC::HardEvent::V_S>(reductionToScalar);
        WaitFlag<AscendC::HardEvent::V_S>(reductionToScalar);
    } else {
        for (int64_t g = 0; g < numGroups_; ++g) {
            float maximum = 0.0f;
            for (int64_t core = 0; core < actualCoreNum_; ++core) {
                const float part = groupMax.GetValue(core * groupStride_ + g);
                maximum = part > maximum ? part : maximum;
            }
            merged.SetValue(g, maximum);
        }
    }
    inQueueGroupMax_.FreeTensor(groupMax);

    int32_t scalarToVector = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
    SetFlag<AscendC::HardEvent::S_V>(scalarToVector);
    WaitFlag<AscendC::HardEvent::S_V>(scalarToVector);

    LocalTensor<T> amaxLocal = outQueueAmax_.AllocTensor<T>();
    asc_vf_call<GroupedQuantCastAmaxVf<T, U, RoundMode>>(
        (__ubuf__ float*)merged.GetPhyAddr(), (__ubuf__ T*)amaxLocal.GetPhyAddr(), numGroups_, vectorLength_);
    outQueueAmax_.EnQue(amaxLocal);
    amaxLocal = outQueueAmax_.DeQue<T>();
    DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(T)), 0, 0, 0};
    DataCopyPad(amaxGm_, amaxLocal, amaxCopyParams);
    outQueueAmax_.FreeTensor(amaxLocal);
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_STATIC_GROUP_REGBASE_H
